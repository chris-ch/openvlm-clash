-- | The layers of the language decoder: runs the order of work of doc/language-order.md on the blocks, with the memories between
-- them, for a pass of one to four positions. The software only starts a pass and says where things lie in DRAM.
--
-- > DRAM -> engine -> wide memory -> vector unit -> INT8 converter -> engine memories -> state unit
-- >    \-> attention unit -/       \-> convolution -/          \-> hidden memory, DRAM   \-> gates -/
--
-- Every layer ends with its MLP: x is normalised and goes through gate and up; SiLU(gate) times up goes through down, and x plus
-- the result goes back to DRAM. Before it, attention:
--
-- * A normal attention layer: Q (with its gate), K and V; the norms of their heads; the rotation; K and V into DRAM behind the
--   positions before; attention of each position to itself and the positions before; times sigmoid(gate); o; plus x.
-- * A linear attention layer: qkv, z, a, b; the short convolution with the three positions before, and SiLU; the gates; the 32
--   heads through the state unit, each with its state from DRAM and back; the norm of each head times SiLU(z); out; plus x.
--
-- After the last layer, if the setting asks for words: the norm of x, the word table through the engine, and the 20 largest values
-- for each position of the pass, in the block of openllm-clash.
module OpenVLM.Language.Layers
  ( Start(..), Step(..), Matrix(..), Progress(..), Best, Candidate(..), linearBeats, normalBeats, layers, sequencer, languageTop, languageSimulationTop
  ) where

import Clash.Annotations.SynthesisAttributes (Attr(StringAttr), annotate)
import Clash.Prelude
import Data.Maybe (fromMaybe, isJust)
import OpenLLM.Arithmetic (delayLine, saturated)
import OpenLLM.Candidates (Candidate(..), candidates)
import OpenVLM.Attention.Scores (KeyScale(KeyScale), QueryScale)
import qualified OpenVLM.Attention.Scores as Scores
import OpenVLM.Attention.Unit (HeadBeat(..))
import qualified OpenVLM.Attention.Unit as Attention
import qualified OpenVLM.Converter as Converter
import qualified OpenVLM.Blocks as Blocks
import OpenVLM.Vision.VectorUnit (Function(..), Operation(..), Size(..))
import qualified OpenVLM.Vision.VectorUnit as Vector
import OpenVLM.Engine (Beat, Mode(..), Row(..))
import qualified OpenVLM.Engine as Engine
import OpenVLM.Language.Convolution (convolution)
import qualified OpenVLM.Language.Convolution as Convolution
import OpenVLM.Language.Gates (gates)
import qualified OpenVLM.Language.Gates as Gates
import OpenVLM.Memory (Address, Burst, Memory(..), Reception(..), Requests(..), Write(..), reader, writeQueue)
import OpenVLM.State.Format (RowScale(..), Slot)
import OpenVLM.State.Unit (stateUnit)
import qualified OpenVLM.State.Unit as State

-- | Where things lie. Weights: one block for each layer, of 'linearBeats' or 'normalBeats', in the order of the model: three linear
-- layers, then a normal one. x: 160 beats for each position. cos and sin: 4 beats for each position. K and V: for each normal layer
-- and each of its 4 heads, 4 beats for each position; their scales 16 bits each, 32 in a beat. Positions: at most 1,024. State:
-- for each linear layer and each of its 32 heads, 516 beats. History of the convolution: for each linear layer, 3 times 512 beats.
-- Word table: the exponent of its matrix in a beat, the norm after the last layer in 160 beats, then a row of 22 beats for each word.
data Start = Start
  { first         :: Unsigned 13   -- ^ the position of the first of the pass
  , count         :: Unsigned 3    -- ^ positions in the pass, 1 to 4
  , firstLayer    :: Unsigned 6    -- ^ 0, except in tests; the addresses below are those of this layer
  , layerCount    :: Unsigned 6    -- ^ at least 1
  , context       :: Unsigned 13   -- ^ positions that K and V have room for in each head, a multiple of 32
  , weightsAt     :: Address
  , hiddenAt      :: Address
  , anglesAt      :: Address
  , keysAt        :: Address
  , valuesAt      :: Address
  , keyScalesAt   :: Address
  , valueScalesAt :: Address
  , statesAt      :: Address
  , historyAt     :: Address
  , wordsAt       :: Address
  , wordCount     :: Unsigned 18   -- ^ rows of the word table to go through after the last layer; 0 for none
  } deriving (Generic, NFDataX, Show, Eq)

-- | Weights of a linear layer and of a normal attention layer, in beats.
linearBeats, normalBeats :: Address
linearBeats = 966669
normalBeats = 917857

-- | The matrices of a linear layer, of a normal one, and of the MLP.
data Matrix = Qkv | Z | A | B | Out | Query | Key | Value | Output | Gate | Up | Down | Words
  deriving (Generic, NFDataX, Show, Eq)

-- | Where the work is, for the software and for tests.
data Progress = Progress
  { step  :: Step
  , layer :: Unsigned 6
  } deriving (Generic, NFDataX, Show, Eq)

-- | For each position of the pass, the 20 largest values of the word table (S16.8), the largest first.
type Best = Vec 4 (Vec 20 (Maybe Candidate))

data Step
  = Idle
  | Constants     -- ^ exponents of the matrices, the norms and the small constants of the layer
  | Reading       -- ^ x and the angles of the positions; in a linear layer the history of the convolution
  | FirstNorm     -- ^ RMSNorm before attention, to INT8
  | HeadNorm      -- ^ the norms of the heads of Q and K, back into the wide memory
  | Rotating      -- ^ the first 64 values of each head of Q and K; Q to the engine memories, K and V to DRAM
  | Waiting       -- ^ until K and V are visible in DRAM
  | Attending
  | Attended      -- ^ attention times sigmoid(gate), to INT8
  | Convolving    -- ^ the short convolution and SiLU, to INT8 in heads of 128; the new history to DRAM
  | Gates         -- ^ sigmoid(b) and softplus(a + bias)
  | Factors       -- ^ the factors of the state unit, from the gates block
  | Recurrence    -- ^ the 32 heads through the state unit
  | GroupNorm     -- ^ the norm of each head of the results, back into the wide memory
  | Weighting     -- ^ the norm times SiLU(z), to INT8
  | Residual      -- ^ o or out + x, to the hidden memory
  | SecondNorm    -- ^ RMSNorm before the MLP, to INT8
  | Product Matrix
  | Gating        -- ^ SiLU(gate) times up, to INT8
  | Final         -- ^ down + x, to DRAM
  | Settling      -- ^ until all writes are visible
  | WordReading   -- ^ the exponent of the word table, the last norm, and x of the positions
  | LastNorm      -- ^ RMSNorm after the last layer, to INT8
  deriving (Generic, NFDataX, Show, Eq)

type Group = Vec 4 (Signed 32)

data Destination = ToHidden | ToWeights | ToAngles | ToHistory
  deriving (Generic, NFDataX, Show, Eq)

data Route
  = RouteNowhere
  | RouteExponents
  | RouteSplit Destination (Unsigned 13)
  | RouteEngine
  | RouteKeyScales
  | RouteValueScales
  | RouteHead
  | RouteConvolution    -- ^ weights of the convolution
  | RouteConstants      -- ^ biases and rates of the gates
  | RouteState          -- ^ a beat of a table of the state
  | RouteRows           -- ^ exponents and lengths of its rows
  deriving (Generic, NFDataX, Show, Eq)

-- | What the vector unit does with the words it is given, one cycle after their address.
data Tag
  = Plain Operation
  | Copying            -- ^ the values unchanged
  | Capturing          -- ^ keep the first word of a pair for the rotation
  | First              -- ^ rotate the first halves of a pair, keep the second word
  | CapturingSecond    -- ^ rotate the second halves, and keep the first word of the next pair
  | Second             -- ^ rotate the second halves, without reading
  | Biased Function    -- ^ the function of the values plus the biases of the gates
  | Windowing          -- ^ not to the vector unit: a window of the convolution, which then goes on to SiLU
  deriving (Generic, NFDataX, Show, Eq)

data Source = FromHidden | FromFirst | FromSecond | FromConstant
  deriving (Generic, NFDataX, Show, Eq)

data Issue = Issue
  { lane    :: Unsigned 2
  , tag     :: Tag
  , source  :: Source         -- ^ of the values
  , word    :: Unsigned 12    -- ^ in the first half of the wide memory, the hidden memory and the history
  , other   :: Unsigned 12    -- ^ in the second half
  , bank    :: Unsigned 2     -- ^ of the second half
  , weight  :: Unsigned 12    -- ^ of a norm, or the group of the biases
  , angle   :: Unsigned 4     -- ^ group of the angles, for the rotation
  , closing :: Bool
  } deriving (Generic, NFDataX, Show, Eq)

-- | Where the values of one position of the pass lie in DRAM, and its place among the positions of K and V.
data Place = Place
  { hidden      :: Address
  , angles      :: Address
  , keyOffset   :: Address        -- ^ 4 beats for each position
  , scaleOffset :: Address        -- ^ 32 positions in a beat
  , entry       :: Unsigned 5     -- ^ in that beat
  } deriving (Generic, NFDataX, Show, Eq)

-- | Groups of four values in a vector of 2,560 and of 9,216.
narrow, wide :: Unsigned 12
narrow = 640
wide = 2304

-- | Every fourth layer is a normal attention layer.
linear :: Unsigned 6 -> Bool
linear l = l .&. 3 /= 3

-- | The norm of a head of the state unit's results sees values with 8 more fraction bits: the small constant under its root must be
-- 2^16 times larger. The vector unit adds its own; the rest comes as one more measured group of c, 0, 0, 0 (python/language.py).
headConstant :: Signed 32
headConstant = 189811

-- | Where a head of the linear attention waits in the state unit: the banks take turns, and each bank has two tables in turn, so
-- that one is loaded while the other is fetched.
slotOf :: Unsigned 6 -> Slot
slotOf t = (resize (t .&. 1) `shiftL` 3) .|. resize ((t `shiftR` 1) .&. 1)

-- | The language decoder with its own calculating blocks.
layers
  :: forall dom. HiddenClockResetEnable dom
  => Signal dom (Maybe Start)   -- ^ ignored while busy
  -> Memory dom
  -> (Signal dom Progress, Requests dom, Signal dom Best)
layers start memory = (progress, requests, best)
 where
  (progress, _, requests, best, inputs) = sequencer start memory (Blocks.blocks inputs)

-- | The language sequencer: it gives the inputs of the shared calculating blocks and takes their outputs.
sequencer
  :: forall dom. HiddenClockResetEnable dom
  => Signal dom (Maybe Start)   -- ^ ignored while busy
  -> Memory dom
  -> Signal dom Blocks.Outputs
  -> (Signal dom Progress, Signal dom Bool, Requests dom, Signal dom Best, Signal dom Blocks.Inputs)   -- ^ working: not idle
sequencer start memory outputs = (uncurry Progress <$> state, working, Requests bursts taken' writes, best, inputs)
 where
  pipe :: NFDataX a => a -> Signal dom a -> Signal dom a
  pipe = delay

  -- ---------------------------------------------------------------------------------------------------------------------
  -- Sequencer: the steps, one after the other

  setting = register (Start 0 1 0 1 32 0 0 0 0 0 0 0 0 0 0 0) ((\s st old -> if st == Idle then fromMaybe old s else old) <$> start <*> stepNow <*> setting)

  state :: Signal dom (Step, Unsigned 6)
  state = register (Idle, 0) nextState
  nextState = transition <$> state <*> start <*> done <*> setting
  stepNow = fst <$> state
  layerNow = snd <$> state

  -- A function of the step from a register of its own: the same value as from the step register, without the decoding in front
  -- of its many loads.
  stepRegister :: NFDataX a => (Step -> a) -> Signal dom a
  stepRegister f = register (f Idle) (f . fst <$> nextState)
  -- For the multiplexers of the chip, which choose more than 2,000 bits.
  working = annotate (StringAttr "max_fanout" "64" :> Nil) (stepRegister (/= Idle))

  transition (s, l) starting finished Start{firstLayer, layerCount, wordCount} = case s of
    Idle -> case starting of
      Just Start{firstLayer = f} -> (Constants, f)
      Nothing -> (s, l)
    _ | not finished -> (s, l)
    Constants      -> (Reading, l)
    Reading        -> (FirstNorm, l)
    FirstNorm      -> (Product (if linear l then Qkv else Query), l)
    Product Query  -> (Product Key, l)
    Product Key    -> (Product Value, l)
    Product Value  -> (HeadNorm, l)
    HeadNorm       -> (Rotating, l)
    Rotating       -> (Waiting, l)
    Waiting        -> (Attending, l)
    Attending      -> (Attended, l)
    Attended       -> (Product Output, l)
    Product Output -> (Residual, l)
    Product Qkv    -> (Product Z, l)
    Product Z      -> (Product A, l)
    Product A      -> (Product B, l)
    Product B      -> (Convolving, l)
    Convolving     -> (Gates, l)
    Gates          -> (Factors, l)
    Factors        -> (Recurrence, l)
    Recurrence     -> (GroupNorm, l)
    GroupNorm      -> (Weighting, l)
    Weighting      -> (Product Out, l)
    Product Out    -> (Residual, l)
    Residual       -> (SecondNorm, l)
    SecondNorm     -> (Product Gate, l)
    Product Gate   -> (Product Up, l)
    Product Up     -> (Gating, l)
    Gating         -> (Product Down, l)
    Product Down   -> (Final, l)
    Final          -> (Settling, l)
    Settling | l + 1 /= firstLayer + layerCount -> (Constants, l + 1)
             | wordCount /= 0 -> (WordReading, l)
             | otherwise -> (Idle, 0)
    WordReading    -> (LastNorm, l)
    LastNorm       -> (Product Words, l)
    Product Words  -> (Idle, 0)

  -- The first cycle of every step; counters of a step start from 0 there. Whether a step is finished is known a cycle late.
  beginning = register False ((/=) <$> state <*> nextState)
  finishedLate = register False finishedNow
  beginningLate = register False beginning
  settled = (\b bl -> not b && not bl) <$> beginning <*> beginningLate
  done = (\ok f w m -> ok && f && not (isJust w) && not (isJust m)) <$> settled <*> finishedLate <*> vectorLanding <*> mantissaLanding
  counter :: KnownNat n => Signal dom Bool -> Signal dom (Unsigned n)
  counter event = n where n = register 0 ((\b e x -> if b then 0 else if e then x + 1 else x) <$> beginning <*> event <*> n)

  -- Where the weights of the present layer begin: the sizes of the layers before, added up as the layers go. The same for K and V
  -- of the present normal layer (keys, values, their scales), and for the state and the history of the present linear layer. At
  -- the start, the setting that arrives, not the one in the register.
  layerEnd = (\s fin -> s == Settling && fin) <$> stepNow <*> done
  layerBase = register 0 ((\st new s e (_, l) b -> case s of
      Idle -> weightsAt (fromMaybe st new)
      _ | e -> b + (if linear l then linearBeats else normalBeats)
        | otherwise -> b) <$> setting <*> start <*> stepNow <*> layerEnd <*> state <*> layerBase)
  cacheBase = register (repeat 0) ((\st new s e (_, l) b -> case s of
      Idle -> let Start{keysAt, valuesAt, keyScalesAt, valueScalesAt} = fromMaybe st new in keysAt :> valuesAt :> keyScalesAt :> valueScalesAt :> Nil
      _ | e && not (linear l) -> zipWith (+) b (layerStrides st)
        | otherwise -> b) <$> setting <*> start <*> stepNow <*> layerEnd <*> state <*> cacheBase) :: Signal dom (Vec 4 Address)
  layerStrides Start{context} = let c = resize context :: Address in (c `shiftL` 4) :> (c `shiftL` 4) :> (c `shiftR` 3) :> (c `shiftR` 3) :> Nil
  -- 32 tables of 516 beats, and 3 times 512 beats.
  linearBase = register (0, 0) ((\st new s e (_, l) (sb, hb) -> case s of
      Idle -> let Start{statesAt, historyAt} = fromMaybe st new in (statesAt, historyAt)
      _ | e && linear l -> (sb + 16512, hb + 1536)
        | otherwise -> (sb, hb)) <$> setting <*> start <*> stepNow <*> layerEnd <*> state <*> linearBase) :: Signal dom (Address, Address)
  stateBase = fst <$> linearBase
  historyBase = snd <$> linearBase
  -- Where each of the 4 heads begins, among K and V and among their scales.
  strides = register (repeat (0, 0)) ((\Start{context} -> map (\g -> let c = resize context :: Address in (fromIntegral g * (c `shiftL` 2), fromIntegral g * (c `shiftR` 5)))
                                                              (indicesI :: Vec 4 (Index 4))) <$> setting) :: Signal dom (Vec 4 (Address, Address))
  -- Where the values of each position lie, calculated ahead in a register.
  places = register (repeat (Place 0 0 0 0 0)) ((\Start{first, hiddenAt, anglesAt} -> map (\l ->
      let p = resize first + fromIntegral l :: Address
      in Place (hiddenAt + 160 * p) (anglesAt + 4 * p) (p `shiftL` 2) (p `shiftR` 5) (truncateB p)) (indicesI :: Vec 4 (Index 4))) <$> setting)
  lanesOf Start{count} = resize count :: Unsigned 14

  -- ---------------------------------------------------------------------------------------------------------------------
  -- Reading from DRAM: every step reads a list of pieces.

  piece :: Step -> Start -> Address -> Unsigned 6 -> Vec 4 Place -> Vec 4 Address -> Vec 4 (Address, Address) -> (Address, Address)
        -> Unsigned 7 -> Maybe (Address, Unsigned 18)
  piece s Start{first, count, wordsAt, wordCount} base l ps cache ss (sb, hb) k = case s of
    Constants | k == 0 -> Just (base, 1)
              | k == 1 -> Just (base + 1, 320)           -- the norms before attention and before the MLP
              | k == 2 -> Just (base + 321, if linear l then 8 else 32)   -- the norm of the heads; or q_norm and k_norm
              | k == 3 && linear l -> Just (base + 329, 1024)              -- the weights of the convolution
              | k == 4 && linear l -> Just (base + 1353, 4)                -- biases and rates of the gates
    Reading | k < 2 * resize count -> Just (if even k then (hidden lanePlace, 160) else (angles lanePlace, 4))
            | k == 2 * resize count && linear l -> Just (hb, 1536)
    WordReading | k == 0 -> Just (wordsAt, 1)
                | k == 1 -> Just (wordsAt + 1, 160)
                | k < 2 + resize count -> Just (hidden (ps !! (truncateB (k - 2) :: Unsigned 2)), 160)
    -- The word table in pieces of 8,192 rows: a piece has at most 2^18 beats.
    Product Words | resize k `shiftL` 13 < wordCount ->
                    Just (wordsAt + 161 + resize k * 180224, 22 * resize (min 8192 (wordCount - (resize k `shiftL` 13))))
    Product m | k == 0 && m /= Words -> Just (base + matrixAt m, rowLength m)
    -- For each position and each head of K and V: scales of K, of V, then K and V up to that position.
    Attending | k < 16 * resize count -> Just (case k .&. 3 of
                  0 -> (cache !! (2 :: Index 4) + snd stride, scaleLength)
                  1 -> (cache !! (3 :: Index 4) + snd stride, scaleLength)
                  2 -> (cache !! (0 :: Index 4) + fst stride, keyLength)
                  _ -> (cache !! (1 :: Index 4) + fst stride, keyLength))
    Recurrence | k < 32 -> Just (sb + (resize k `shiftL` 9) + (resize k `shiftL` 2), 516)
    _ -> Nothing
   where
    lanePlace = ps !! (truncateB (k `shiftR` 1) :: Unsigned 2)
    stride = ss !! (truncateB (k `shiftR` 2) :: Unsigned 2)
    visible = resize first + resize (k `shiftR` 4) + 1 :: Unsigned 18
    scaleLength = (visible + 31) `shiftR` 5
    keyLength = visible `shiftL` 2
    mlpAt = if linear l then 364045 else 315233
    matrixAt m = case m of
      Qkv -> 1357
      Z -> 181581
      A -> 271693
      B -> 273069
      Out -> 274445
      Query -> 353
      Key -> 180577
      Value -> 203105
      Output -> 225633
      Gate -> mlpAt
      Up -> mlpAt + 202752
      Down -> mlpAt + 405504
      Words -> 0
  rowCount :: Matrix -> Unsigned 14
  rowCount m = case m of { Qkv -> 8192; Z -> 4096; A -> 32; B -> 32; Out -> 2560; Query -> 8192; Key -> 1024; Value -> 1024
                         ; Output -> 2560; Down -> 2560; _ -> 9216 }
  rowLength :: Matrix -> Unsigned 18
  rowLength m = case m of { Qkv -> 180224; Z -> 90112; A -> 1376; B -> 1376; Out -> 89600; Query -> 180224; Key -> 22528; Value -> 22528
                          ; Output -> 89600; Down -> 197120; _ -> 202752 }
  pieceNow k = piece <$> stepNow <*> setting <*> layerBase <*> layerNow <*> places <*> cacheBase <*> strides <*> linearBase <*> k

  (bursts, receiver, _) = reader beginning beginningLate pieceNow (burstAccepted memory) taken'
  pieceNumber = pieceAt <$> receiver
  beatNumber = beatAt <$> receiver
  allReceived = (\b r -> not b && pieceLength r == 0) <$> beginning <*> receiver

  elementsOf :: Beat -> Vec 16 (Signed 32)
  elementsOf b = reverse (bitCoerce b)
  groupsOf :: Beat -> Vec 4 Group
  groupsOf = unconcat d4 . elementsOf

  -- Where the incoming beat goes, decided a cycle ahead in a register.
  arriving = incoming memory
  route = register RouteNowhere ((\s st l b t (Reception k i n) -> if b then routeOf s st l 0 0 else if not t then routeOf s st l k i
                                                                  else if i + 1 == n then routeOf s st l (k + 1) 0 else routeOf s st l k (i + 1))
                                 <$> stepNow <*> setting <*> layerNow <*> beginning <*> taken' <*> receiver)
  routeOf :: Step -> Start -> Unsigned 6 -> Unsigned 7 -> Unsigned 18 -> Route
  routeOf s Start{count} l k i = case s of
    Constants | k == 0 -> RouteExponents
              | k == 1 -> RouteSplit ToWeights (resize i * 4)
              | k == 2 -> RouteSplit ToWeights (1280 + resize i * 4)
              | k == 3 && linear l -> RouteConvolution
              | otherwise -> RouteConstants
    Reading | k == 2 * resize count -> RouteSplit ToHistory (resize i * 4)
            | even k -> RouteSplit ToHidden (resize i * 4)
            | otherwise -> RouteSplit ToAngles (resize i * 4)
    Product _ -> RouteEngine
    Attending -> case k .&. 3 of { 0 -> RouteKeyScales; 1 -> RouteValueScales; _ -> RouteHead }
    Recurrence -> if i < 512 then RouteState else RouteRows
    WordReading | k == 0 -> RouteExponents
                | k == 1 -> RouteSplit ToWeights (resize i * 4)
                | otherwise -> RouteSplit ToHidden (resize i * 4)
    _ -> RouteNowhere
  lanePiece = (\s k -> truncateB (if s == WordReading then k - 2 else k `shiftR` 1)) <$> stepNow <*> pieceNumber :: Signal dom (Unsigned 2)

  taken' = (\a r room' ready' load rows -> isJust a && case r of
      RouteSplit _ _ -> room'
      RouteHead -> ready'
      RouteState -> load
      RouteRows -> load && rows
      RouteNowhere -> False
      _ -> True) <$> arriving <*> route <*> splitterFree <*> (Attention.ready <$> attended) <*> loadAllowed <*> serialiserFree
  arrived = (\t a -> if t then a else Nothing) <$> taken' <*> arriving
  -- A route that takes every beat does not wait for taken', which depends on many blocks: the same beats, a shorter path.
  arrivedAt r = (\a t x -> if x == r && (unconditional r || t) then a else Nothing) <$> arriving <*> taken' <*> route
  unconditional r = case r of
    RouteSplit _ _ -> False
    RouteHead -> False
    RouteState -> False
    RouteRows -> False
    RouteNowhere -> False
    _ -> True

  -- A beat of 32-bit values goes into a memory one group per cycle.
  splitter :: Signal dom (Maybe (Destination, Unsigned 2, Unsigned 13, Vec 4 Group, Index 4))
  splitter = register Nothing ((\a r l s -> case (a, r) of
      (Just b, RouteSplit d w) | free s -> Just (d, l, w, groupsOf b, 0)
      _ -> case s of
        Just (d, l', w, gs, i) | i /= 3 -> Just (d, l', w, gs, i + 1)
        _ -> Nothing) <$> arrived <*> route <*> lanePiece <*> splitter)
  free s = case s of { Nothing -> True; Just (_, _, _, _, i) -> i == 3 }
  splitterFree = free <$> splitter
  splitOf d = (\s -> case s of
      Just (d', l, w, gs, i) | d' == d -> Just (l, w + fromIntegral i, gs !! i)
      _ -> Nothing) <$> splitter

  -- ---------------------------------------------------------------------------------------------------------------------
  -- Memories on the chip

  -- The exponents of the matrices of the layer: linear qkv, z, a, b, out, gate, up, down; normal q, k, v, o, gate, up, down.
  exponents = register (repeat 0) ((\a old -> maybe old (\b -> reverse (bitCoerce (truncateB b :: BitVector 64))) a) <$> arrivedAt RouteExponents <*> exponents)
                :: Signal dom (Vec 8 (Signed 8))
  -- The norm before attention in words 0 to 639, the one before the MLP in 640 to 1,279, then q_norm and k_norm, or the norm of the
  -- heads of the state unit's results.
  weightWords = blockRam (replicate (SNat @1408) (repeat 0)) readWeight (fmap (\(_, w, g) -> (truncateB w :: Unsigned 12, g)) <$> splitOf ToWeights)
  -- cos and sin of four positions, 16 words each.
  angleWords = blockRam (replicate d64 (repeat 0)) readAngle
                        (fmap (\(l, w, g) -> (resize l * 16 + resize (truncateB w :: Unsigned 4) :: Unsigned 6, g)) <$> splitOf ToAngles) :: Signal dom Group
  -- x of four positions. Written from DRAM or by the residual addition.
  hiddenWords = map (\n -> blockRam (replicate d640 (repeat 0)) readHidden
                       ((\s r -> case s of
                           Just (l, w, g) -> if l == fromIntegral n then Just (truncateB w, g) else Nothing
                           Nothing -> r >>= \(l, w, g) -> if l == fromIntegral n then Just (w, g) else Nothing) <$> splitOf ToHidden <*> residualWrite))
                    (indicesI :: Vec 4 (Index 4))
  -- The three positions before the pass, as qkv gave them, the oldest first: 2,048 words each.
  historyWords = map (\j -> blockRam (replicate (SNat @2048) (repeat 0)) readHistory
                         ((\s -> s >>= \(_, w, g) -> if w `shiftR` 11 == fromIntegral j then Just (truncateB w :: Unsigned 11, g) else Nothing) <$> splitOf ToHistory))
                     (indicesI :: Vec 3 (Index 3))
  -- The weights of the convolution: a beat holds 8 channels, the 4 weights of each the oldest first.
  convolutionWords = blockRam (replicate d1024 0) readConvolution ((\a i -> (\b -> (truncateB i :: Unsigned 10, b)) <$> a) <$> arrivedAt RouteConvolution <*> beatNumber)
                       :: Signal dom Beat
  -- Biases (S16.16) and rates (mantissa | exponent << 17) of the 32 heads of the gates.
  smallConstants = register (repeat 0, repeat 0) ((\a i (bs, rs) -> case a of
      Just b -> let ws = reverse (bitCoerce b) :: Vec 16 (BitVector 32)
                    put old h = if h then (takeI old :: Vec 16 (BitVector 32)) ++ ws else ws ++ (dropI old :: Vec 16 (BitVector 32))
                in if i < 2 then (put bs (i == 1), rs) else (bs, put rs (i == 3))
      Nothing -> (bs, rs)) <$> arrivedAt RouteConstants <*> beatNumber <*> smallConstants)
  biases = map unpack . fst <$> smallConstants :: Signal dom (Vec 32 (Signed 32))
  rates = map unpack . snd <$> smallConstants :: Signal dom (Vec 32 (Unsigned 32))

  -- Results of a matrix: one row gives a value for each of four positions; four rows make a word of each position. Results of
  -- attention: one element of each of the four query heads of a round; four elements make a word of each head.
  -- Q, qkv, o, out, gate and down go to the first half; K, V, z, a, b, up and attention to the second, so that two words can be
  -- read at once.
  rowCounter = counter (isJust <$> rowResults) :: Signal dom (Unsigned 14)
  rowResults = (\s r a -> case s of { Attending -> snd <$> a; Product _ -> r; _ -> Nothing })
               <$> stepNow <*> (Engine.outputs <$> engineResults) <*> (Attention.results <$> attended)
  rowBuffer = register (repeat (repeat 0)) ((\r n old -> maybe old (\v -> replace (truncateB n :: Unsigned 2) v old) r) <$> rowResults <*> rowCounter <*> rowBuffer)
                :: Signal dom (Vec 4 (Vec 4 (Signed 32)))
  rowOffset = (\case { Product Value -> 256; Product A -> 1024; Product B -> 1032; _ -> 0 }) <$> stepNow :: Signal dom (Unsigned 12)
  wideWrite = (\s r n b o -> if s == Product Words then Nothing else r >>= \v -> if truncateB n == (3 :: Unsigned 2) then Just (truncateB (n `shiftR` 2) + o, transpose (init b :< v)) else Nothing)
              <$> stepNow <*> rowResults <*> rowCounter <*> rowBuffer <*> rowOffset
  toSecond = (`elem` (Product Key :> Product Value :> Product Up :> Product Z :> Product A :> Product B :> Attending :> Nil)) <$> stepNow
  half h = map (\n -> blockRam (replicate (SNat @2304) (repeat 0)) (if h then readSecond else readFirst)
                 (entryOf h (fromIntegral n) <$> wideWrite <*> toSecond <*> bankWrite))
               (indicesI :: Vec 4 (Index 4))
  entryOf :: Bool -> Unsigned 2 -> Maybe (Unsigned 12, Vec 4 Group) -> Bool -> Maybe (Bool, Unsigned 2, Unsigned 12, Group) -> Maybe (Unsigned 12, Group)
  entryOf h n w s nw = case w of
    Just (a, ws) | s == h -> Just (a, ws !! n)
    _ -> case nw of
      Just (h', l, a, g) | h' == h && l == n -> Just (a, g)
      _ -> Nothing
  firstWords = half False
  secondWords = half True
  -- Writes into one bank: the norms of heads, and the results of the state unit.
  bankWrite = (<|>) <$> normWrite <*> recurrenceWrite

  -- INT8 inputs of the engine, in the store of the shared blocks: for each position two halves of 64 values per block of 128, and
  -- here a mantissa per block. During attention, Q instead: lane h holds query head h of each round, a head in two blocks. In a
  -- linear layer, q, k and v of each position wait there for the state unit.
  vectorLanding = register Nothing convertedVector
  mantissaLanding = register Nothing mantissaWrite
  mantissaWords = map (\n -> pipe 0 (asyncRam d72 engineAddress
                     ((\w -> w >>= \(l, b, m) -> if l == fromIntegral n then Just (b, m) else Nothing) <$> mantissaLanding))) (indicesI :: Vec 4 (Index 4))
  vectorPowers = register (repeat 0) ((\p l old -> maybe old (\e -> replace l e old) p) <$> powerWrite <*> scaleLane <*> vectorPowers)
                   :: Signal dom (Vec 4 (Signed 6))

  -- ---------------------------------------------------------------------------------------------------------------------
  -- Engine and attention

  matrixNow = (\case { Product m -> m; _ -> Gate }) <$> stepNow
  -- In a register: it changes only when a step begins, and no beat comes then.
  engineRow = register (Row Weights 2 20) ((\s m -> case s of
      Attending -> Row KeyQuery 0 4
      _ -> case m of
        Down -> Row Weights 5 72
        _ | m == Output || m == Out -> Row Weights 3 32
          | m == A || m == B -> Row Weights 3 40   -- two 4-bit terms: the inputs come twice
          | otherwise -> Row Weights 2 20) <$> stepNow <*> matrixNow)
  exponentOf :: Unsigned 6 -> Matrix -> Index 8
  exponentOf l m
    | m == Words = 0
    | linear l = case m of { Qkv -> 0; Z -> 1; A -> 2; B -> 3; Out -> 4; Gate -> 5; Up -> 6; _ -> 7 }
    | otherwise = case m of { Query -> 0; Key -> 1; Value -> 2; Output -> 3; Gate -> 4; Up -> 5; _ -> 6 }
  -- The values of the word table with 8 fraction bits instead of 16.
  amounts = (\l m es ps -> map (\p -> fromIntegral (extend p - (es !! exponentOf l m) + (if m == Words then 8 else 0) :: Signed 8)) ps)
            <$> layerNow <*> matrixNow <*> exponents <*> vectorPowers
  engineBeats = (\s a k -> case s of { Just True -> k; Just False -> a; Nothing -> Nothing }) <$> engineSource <*> arrivedAt RouteEngine <*> (Attention.keys <$> attended)
  engineSource = stepRegister (\case { Attending -> Just True; Product _ -> Just False; _ -> Nothing })
  engineRequest = Blocks.request <$> outputs
  engineResults = Blocks.results <$> outputs
  -- Q times K reads the two blocks of the round's heads, a half of a block for each beat of K. The state unit's inputs read
  -- whole blocks.
  engineAddress = (\s r q i -> case s of
      Attending -> (resize q `shiftL` 1) + (r `shiftR` 1)
      Recurrence -> i
      Product m | (m == A || m == B) && r >= 20 -> r - 20
      _ -> r) <$> stepNow <*> engineRequest <*> roundNow <*> inputAddress
  wholeVectors = Blocks.stored <$> outputs
  -- Q times K uses one half of the block, chosen a cycle before the read.
  attendingHalf = (\s r -> if s == Attending then Just (lsb r) else Nothing) <$> stepNow <*> engineRequest

  -- A round: the four query heads of one position that share a head of K and V. Rounds follow position after position.
  roundNow = counter ((\t r (Reception k i n) -> t && r == RouteHead && k .&. 3 == 3 && i + 1 == n) <$> taken' <*> route <*> receiver) :: Signal dom (Unsigned 4)
  -- Scales of K and V of the present round, from small memories: 32 in a beat.
  scaleMemory r = asyncRam d32 ((\i -> truncateB (i `shiftR` 7)) <$> beatNumber) ((\a i -> (\b -> (truncateB i :: Unsigned 5, b)) <$> a) <$> arrivedAt r <*> beatNumber)
  keyScaleWords = scaleMemory RouteKeyScales
  valueScaleWords = scaleMemory RouteValueScales
  headBeat = (\a r (Reception k i _) ks vs Start{first} q -> case (a, r) of
      (Just b, RouteHead) ->
        let e = (if k .&. 3 == 2 then ks else vs) :: Beat
            v = i `shiftR` 2
            s = (reverse (bitCoerce e) :: Vec 32 (BitVector 16)) !! (truncateB v :: Unsigned 5)
            visible = resize first + resize (q `shiftR` 2) + 1 :: Unsigned 18
        in Just (HeadBeat (KeyScale (unpack (slice d10 d0 s)) (signExtend (unpack (slice d15 d11 s) :: Signed 5)) (v == 0) (v + 1 == visible)) b)
      _ -> Nothing) <$> arriving <*> route <*> receiver <*> keyScaleWords <*> valueScaleWords <*> setting <*> roundNow
  -- The scales of Q: for each round, those of its four heads.
  queryScales = register (repeat (repeat (0, 0))) ((\s sc (l, b) old -> case sc of
      Just x | s == Rotating && b < 16 ->
        let r = (resize l `shiftL` 2) + truncateB (b `shiftR` 2) :: Unsigned 4
        in replace r (replace (truncateB b :: Unsigned 2) (Converter.mantissa x, Converter.power x) (old !! r)) old
      _ -> old) <$> stepNow <*> scales <*> scalePlace <*> queryScales) :: Signal dom (Vec 16 (Vec 4 QueryScale))
  attended = Blocks.attended <$> outputs

  -- ---------------------------------------------------------------------------------------------------------------------
  -- Vector unit: words from the memories, one group per cycle, lane after lane

  -- Lane, phase, part, number. A lane of 4 means the step has issued everything. Parts are heads.
  feeder :: Signal dom (Unsigned 3, Unsigned 2, Unsigned 5, Unsigned 12)
  feeder = register (0, 0, 0, 0) (nextFeed <$> beginning <*> stepNow <*> setting <*> feeder <*> (Vector.ready <$> vectorOut) <*> room)
  issue = (\b s f ok -> if b then Nothing else feederIssue s f ok) <$> beginning <*> stepNow <*> feeder <*> room
  room = (< 24) <$> queued

  nextFeed b s Start{count} (l, ph, p, i) r ok
    | b = (0, 0, 0, 0)
    | l == 4 = (l, ph, p, i)
    | otherwise = case s of
        FirstNorm -> norm narrow narrow following
        SecondNorm -> norm narrow narrow following
        LastNorm -> norm narrow narrow following
        HeadNorm -> norm 64 64 (if p == 19 then following else (l, 0, p + 1, 0))
        GroupNorm -> norm 33 32 (if p == 31 then following else (l, 0, p + 1, 0))   -- one more group: the constant
        Rotating | not ok -> (l, ph, p, i)
                 | ph == 0 -> if i == 16 then (l, 1, p, 16) else (l, 0, p, i + 1)
                 | i /= 63 -> (l, 1, p, i + 1)
                 | p == 23 -> following
                 | otherwise -> (l, if p < 19 then 0 else 1, p + 1, 0)   -- heads of V are not rotated
        Convolving | not ok -> (l, ph, p, i)
                   | otherwise -> plain 2048
        Gates -> plain 16
        Factors -> plain 32
        Weighting -> plain 1024
        Gating -> plain wide
        Attended -> plain 1024
        Residual -> plain narrow
        Final | not ok -> (l, ph, p, i)
              | otherwise -> plain narrow
        _ -> (l, ph, p, i)
   where
    following = if l + 1 == resize count then (4, 0, 0, 0) else (l + 1, 0, 0, 0)
    plain n = if i == n - 1 then following else (l, 0, p, i + 1)
    norm measured n after = case ph of
      0 -> if i == measured - 1 then (l, 1, p, 0) else (l, 0, p, i + 1)
      1 -> if i < 5 then (l, 1, p, i + 1) else if r then (l, 2, p, 0) else (l, 1, p, i)
      _ -> if i == n - 1 then after else (l, 2, p, i + 1)
  feederIssue s (l, ph, p, i) ok
    | l == 4 = Nothing
    | otherwise = case s of
        FirstNorm -> norm 0
        SecondNorm -> norm narrow
        LastNorm -> norm 0
        HeadNorm -> case ph of
          0 -> Just (onHead (Plain (Measurement Elements256)) i (i == 63))
          1 -> Nothing
          _ -> Just ((onHead (Plain Normalisation) i (i == 63)) { weight = 1280 + (if p < 16 then 0 else 64) + i })
        -- A head of the state unit's results: 32 words, 32 apart.
        GroupNorm -> let place = (resize p `shiftL` 5) + i in case ph of
          0 | i == 32 -> Just (Issue lane' (Plain (Measurement Elements128)) FromConstant 0 0 lane' 0 0 True)
            | otherwise -> Just (Issue lane' (Plain (Measurement Elements128)) FromFirst place 0 lane' 0 0 False)
          1 -> Nothing
          _ -> Just (Issue lane' (Plain Normalisation) FromFirst place 0 lane' (1280 + i) 0 (i == 31))
        Rotating | not ok -> Nothing
                 | ph == 0 -> Just (rotation i)
                 | otherwise -> Just (onHead Copying i False)
        Convolving | ok -> Just (Issue lane' Windowing FromFirst i 0 lane' 0 0 False)
        -- b to sigmoid, then a + bias to softplus.
        Gates | i < 8 -> Just (Issue lane' (Plain (Curve Sigmoid)) FromSecond 0 (1032 + i) lane' 0 0 False)
              | otherwise -> Just (Issue lane' (Biased Softplus) FromSecond 0 (1024 + i - 8) lane' (i - 8) 0 False)
        Weighting -> Just (Issue lane' (Plain (Gated Silu)) FromSecond i i lane' 0 0 (i == 1023))
        Gating -> Just (Issue lane' (Plain (Gated Silu)) FromFirst i i lane' 0 0 (i == wide - 1))
        -- Head j of the position: its gate in the first half, its result of attention in the second, bank j mod 4, round j / 4.
        Attended -> let j = i `shiftR` 6
                        e = i .&. 63
                    in Just (Issue lane' (Plain (Gated Sigmoid)) FromFirst ((j `shiftL` 7) + 64 + e)
                                   ((((resize l `shiftL` 2) + (j `shiftR` 2)) `shiftL` 6) + e) (truncateB j) 0 0 (i == 1023))
        Residual -> Just (Issue lane' (Plain Addition) FromFirst i 0 lane' 0 0 (i == narrow - 1))
        Final | ok -> Just (Issue lane' (Plain Addition) FromFirst i 0 lane' 0 0 (i == narrow - 1))
        _ -> Nothing
   where
    lane' = truncateB l
    norm offset = case ph of
      0 -> Just (Issue lane' (Plain (Measurement Elements2048)) FromHidden i 0 lane' 0 0 (i == narrow - 1))
      1 -> Nothing
      _ -> Just (Issue lane' (Plain Normalisation) FromHidden i 0 lane' (offset + i) 0 (i == narrow - 1))
    -- A head of Q in the first half, 128 words apart (each with its gate); K and V in the second, 64 words apart.
    base = if p < 16 then resize p `shiftL` 7 else resize (p - 16) `shiftL` 6 :: Unsigned 12
    onHead t n c = Issue lane' t (if p < 16 then FromFirst else FromSecond) (base + n) (base + n) lane' 0 0 c
    -- 17 cycles for the first 64 values of a head: words A and B of 8 pairs, and one more for the last group.
    rotation c
      | c == 16 = (onHead Second 0 False) { angle = 15 }
      | even c = (onHead (if c == 0 then Capturing else CapturingSecond) (c `shiftR` 1) False) { angle = truncateB (c - 1) }
      | otherwise = (onHead First ((c `shiftR` 1) + 8) False) { angle = truncateB (c - 1) }

  issue1 = pipe Nothing issue
  readFirst = maybe 0 word <$> issue
  readSecond = maybe 0 other <$> issue
  readHidden = (\x -> truncateB x :: Unsigned 10) <$> readFirst
  readHistory = (\x -> truncateB x :: Unsigned 11) <$> readFirst
  readConvolution = (\x -> truncateB (x `shiftR` 1) :: Unsigned 10) <$> readFirst
  readWeight = maybe 0 weight <$> issue
  readAngle = maybe 0 (\x -> resize (lane x) * 16 + resize (angle x)) <$> issue :: Signal dom (Unsigned 6)
  -- One more register after each read, which Vivado can place in the memory's own output register: the words of the wide
  -- memory have far to go. The vector unit receives each group a cycle later; what is read does not change.
  issue2 = pipe Nothing issue1
  firstAll = bundle (map (pipe (repeat 0)) firstWords)
  first2 = (\is vs -> maybe (repeat 0) (\x -> vs !! lane x) is) <$> issue2 <*> firstAll
  second2 = (\is vs -> maybe (repeat 0) (\x -> vs !! bank x) is) <$> issue2 <*> bundle (map (pipe (repeat 0)) secondWords)
  hidden2 = (\is vs -> maybe (repeat 0) (\x -> vs !! lane x) is) <$> issue2 <*> bundle (map (pipe (repeat 0)) hiddenWords)
  data2 = (\is f s h -> case source <$> is of
      Just FromFirst -> f
      Just FromSecond -> s
      Just FromConstant -> headConstant :> 0 :> 0 :> 0 :> Nil
      _ -> h) <$> issue2 <*> first2 <*> second2 <*> hidden2
  pairA = register (repeat 0) ((\is w old -> case tag <$> is of { Just Capturing -> w; Just CapturingSecond -> w; _ -> old }) <$> issue2 <*> data2 <*> pairA)
  pairB = register (repeat 0) ((\is w old -> case tag <$> is of { Just First -> w; _ -> old }) <$> issue2 <*> data2 <*> pairB)
  -- In two cycles: the choices first, then the bias of the gates added. A biased group carries its bias in 'other' meanwhile.
  groups = fmap finish <$> register Nothing chosen
  finish (biased, g) = if biased then g { Vector.values = zipWith saturatingAdd (Vector.values g) (Vector.other g), Vector.other = repeat 0 } else g
  chosen = (\is d f s h a b wt turns bs -> is >>= \x -> fmap (\g -> (isBiased (tag x), g)) $
      let zero = repeat 0
          firsts p q = p !! (0 :: Index 4) :> q !! (0 :: Index 4) :> p !! (1 :: Index 4) :> q !! (1 :: Index 4) :> Nil
          seconds p q = p !! (2 :: Index 4) :> q !! (2 :: Index 4) :> p !! (3 :: Index 4) :> q !! (3 :: Index 4) :> Nil
          rotated v = Just (Vector.Group Rotation v turns zero 0 False)
          -- The function of one half of the wide memory, times the other half.
          otherHalf = if source x == FromSecond then f else s
          bias = (unconcat d4 bs :: Vec 8 Group) !! (truncateB (weight x) :: Unsigned 3)
      in case tag x of
        Plain (Measurement n) -> Just (Vector.Group (Measurement n) d zero zero 0 (closing x))
        Plain Normalisation   -> Just (Vector.Group Normalisation d wt zero 0 (closing x))
        Plain (Gated g)       -> Just (Vector.Group (Gated g) d otherHalf zero 0 (closing x))
        Plain (Curve g)       -> Just (Vector.Group (Curve g) d zero zero 0 False)
        Plain o               -> Just (Vector.Group o f h zero 0 (closing x))
        Biased g              -> Just (Vector.Group (Curve g) d bias zero 0 False)
        Copying               -> Just (Vector.Group Addition d zero zero 0 False)
        Capturing             -> Nothing
        First                 -> rotated (firsts a d)
        CapturingSecond       -> rotated (seconds a b)
        Second                -> rotated (seconds a b)
        Windowing             -> Nothing)
    <$> issue2 <*> data2 <*> first2 <*> second2 <*> hidden2 <*> pairA <*> pairB <*> pipe (repeat 0) weightWords <*> pipe (repeat 0) angleWords <*> pipe (repeat 0) biases
  isBiased = \case { Biased _ -> True; _ -> False }
  saturatingAdd :: Signed 32 -> Signed 32 -> Signed 32
  saturatingAdd v c = let t = add v c :: Signed 33 in if t > fromIntegral (maxBound :: Signed 32) then maxBound
                                                      else if t < fromIntegral (minBound :: Signed 32) then minBound else truncateB t

  -- The convolution of a position: the three positions before the pass, then those of the pass, as one list; a window is the
  -- position and the three before it. Its results go on to SiLU.
  sequence2 = (++) <$> bundle (map (pipe (repeat 0)) historyWords) <*> firstAll :: Signal dom (Vec 7 Group)
  window2 = (\is ws c -> is >>= \x -> if tag x /= Windowing then Nothing else
      let taps = map (\j -> ws !! (resize (lane x) + j :: Unsigned 3)) (0 :> 1 :> 2 :> 3 :> Nil) :: Vec 4 Group
          weights8 = unconcat d4 (reverse (bitCoerce c) :: Vec 32 (Signed 16)) :: Vec 8 (Vec 4 (Signed 16))
          ownWeights = if lsb (word x) == 0 then takeI weights8 else dropI weights8 :: Vec 4 (Vec 4 (Signed 16))
      in Just (Convolution.Window (transpose taps) ownWeights)) <$> issue2 <*> sequence2 <*> pipe 0 convolutionWords
  convolved = (fmap (\v -> Vector.Group (Curve Silu) v (repeat 0) (repeat 0) 0 False)) <$> convolution window2
  -- A register in front: the words come straight out of block RAMs, and the vector unit uses them as addresses of its tables.
  vectorOut = Blocks.vectorOut <$> outputs

  -- The new history: the last three positions of that list, written to DRAM while the first position is convolved.
  historyBuffer = register (repeat (repeat (repeat 0))) ((\is ws Start{count} old -> case is of
      Just x | tag x == Windowing && lane x == 0 ->
        map (\j -> replace (truncateB (word x) :: Unsigned 2) (ws !! (resize count + j :: Unsigned 3)) (old !! j)) (0 :> 1 :> 2 :> Nil)
      _ -> old) <$> issue2 <*> sequence2 <*> setting <*> historyBuffer) :: Signal dom (Vec 3 (Vec 4 Group))
  historyOut = register Nothing ((\is ws Start{count} old buffer -> case is of
      Just x | tag x == Windowing && lane x == 0 && truncateB (word x) == (3 :: Unsigned 2) ->
        let complete = map (\j -> init (buffer !! j) :< (ws !! (resize count + j :: Unsigned 3))) (0 :> 1 :> 2 :> Nil)
        in Just (word x `shiftR` 2, complete, 0 :: Unsigned 2)
      _ -> case old of
        Just (w, bs, j) | j /= 2 -> Just (w, bs, j + 1)
        _ -> Nothing) <$> issue2 <*> sequence2 <*> setting <*> historyOut <*> historyBuffer)
  historyWrite = (\h hb -> h >>= \(w, bs, j) -> Just (Write (hb + (resize j `shiftL` 9) + resize w) maxBound (pack (reverse (concat (bs !! j))))))
                 <$> historyOut <*> historyBase

  -- Results of the vector unit, in the order of the groups: (lane, group) counted instead of divided.
  period = (\case { Gating -> wide; HeadNorm -> 1280; Rotating -> 1536; Attended -> 1024; Convolving -> 2048; Gates -> 16
                  ; GroupNorm -> 1024; Weighting -> 1024; _ -> narrow }) <$> stepNow
  blocksPer = (\case { Gating -> 72; Rotating -> 24; Attended -> 32; Convolving -> 64; Weighting -> 32; _ -> 20 }) <$> stepNow :: Signal dom (Unsigned 12)
  placeCounter :: Signal dom (Unsigned 12) -> Signal dom Bool -> Signal dom (Unsigned 2, Unsigned 12)
  placeCounter p event = c
   where c = register (0, 0) ((\b n e (l, q) -> if b then (0, 0) else if not e then (l, q) else if q + 1 == n then (l + 1, 0) else (l, q + 1))
                              <$> beginning <*> p <*> event <*> c)
  results = Vector.results <$> vectorOut
  resultPlace = placeCounter period (isJust <$> results)
  resultCount = counter (isJust <$> results) :: Signal dom (Unsigned 14)

  -- The norms of the heads go back to where the head came from.
  normWrite = (\s r (l, q) -> r >>= \(v, _) -> case s of
      HeadNorm -> let p = q `shiftR` 6
                      e = q .&. 63
                  in Just (if p < 16 then (False, l, (p `shiftL` 7) + e, v) else (True, l, ((p - 16) `shiftL` 6) + e, v))
      GroupNorm -> Just (False, l, q, v)
      _ -> Nothing)
    <$> stepNow <*> results <*> resultPlace
  residualWrite = (\s r (l, q) -> if s /= Residual then Nothing else (\(v, _) -> (l, truncateB q :: Unsigned 10, v)) <$> r)
                  <$> stepNow <*> results <*> resultPlace
  -- sigmoid(b) and softplus(a + bias) of each position, 32 of each.
  gateWrite = (\s r (l, q) -> if s /= Gates then Nothing else (\(v, _) -> (q >= 8, (resize l `shiftL` 3) + truncateB (q .&. 7) :: Unsigned 5, v)) <$> r)
              <$> stepNow <*> results <*> resultPlace
  gateMemory speeds = asyncRam d32 (gateAddress <$> factorFeed) ((\w -> w >>= \(sp, a, v) -> if sp == speeds then Just (a, v) else Nothing) <$> gateWrite)
  gateAddress f = maybe 0 (\(l, t) -> (resize l `shiftL` 3) + truncateB (t `shiftR` 2)) f :: Unsigned 5
  betaWords = gateMemory False
  speedWords = gateMemory True

  -- To INT8: blocks of 128 values; for Q, K and V a block of 256 for each head, K and V with mantissas of 11 bits; for the
  -- convolution a block for each head of 128.
  converterInput = (\s r (_, q) n -> r >>= \(v, _) -> case s of
      Rotating -> Just (Converter.Group v (q >= 1024) (q .&. 63 == 63) (q .&. 63 == 63))
      Convolving -> Just (Converter.Group v False (q .&. 31 == 31) (q .&. 31 == 31))
      _ | s == FirstNorm || s == SecondNorm || s == LastNorm || s == Gating || s == Attended || s == Weighting -> Just (Converter.Group v False (q .&. 31 == 31) (q + 1 == n))
        | otherwise -> Nothing)
    <$> stepNow <*> results <*> resultPlace <*> period
  small = Blocks.small <$> outputs
  scales = Blocks.scales <$> outputs
  squares = Blocks.squares <$> outputs

  -- The inputs of the calculating blocks.
  inputs = Blocks.Inputs <$> engineRow <*> engineBeats <*> engineAddress <*> convertedVector <*> attendingHalf <*> bundle mantissaWords
             <*> amounts <*> pure Scores.Elements256
             <*> ((!!) <$> queryScales <*> roundNow) <*> headBeat <*> converterInput <*> register Nothing ((<|>) <$> groups <*> convolved)
  smallPlace = placeCounter period (isJust <$> small)
  scalePlace = placeCounter blocksPer (isJust <$> scales)
  squarePlace = placeCounter (pure 64) (isJust <$> squares)
  smallCount = counter (isJust <$> small) :: Signal dom (Unsigned 14)
  scaleCount = counter (isJust <$> scales) :: Signal dom (Unsigned 9)
  squareCount = counter (isJust <$> squares) :: Signal dom (Unsigned 9)
  ownScales = (\s -> s == Rotating || s == Convolving) <$> stepNow   -- not scales for the engine

  -- For the gates: the sums of the squares of each head of q and of k, and the scale of each head of V.
  squareMemory keys = asyncRam d64 ((\f -> maybe 0 (\(l, t) -> (resize l `shiftL` 4) + resize (t `shiftR` 1)) f :: Unsigned 6) <$> factorFeed)
    ((\s sq (l, b) -> if s /= Convolving then Nothing else sq >>= \x ->
        if b < 32 && (b >= 16) == keys then Just ((resize l `shiftL` 4) + truncateB (b .&. 15) :: Unsigned 6, x) else Nothing) <$> stepNow <*> squares <*> squarePlace)
  querySquareWords = squareMemory False
  keySquareWords = squareMemory True
  valueScaleWords' = asyncRam d128 ((\f -> maybe 0 (\(l, t) -> (resize l `shiftL` 5) + resize t) f :: Unsigned 7) <$> factorFeed)
    ((\s sc (l, b) -> if s /= Convolving || b < 32 then Nothing else (\x -> ((resize l `shiftL` 5) + truncateB (b - 32) :: Unsigned 7, (Converter.mantissa x, Converter.power x))) <$> sc)
     <$> stepNow <*> scales <*> scalePlace)

  -- INT8 values: 16 groups make a half block, or a beat for DRAM. The first 16 groups of a rotated head come in pairs: elements
  -- 2j, 2j + 32, 2j + 1, 2j + 33.
  packer = register (repeat 0) (fst <$> packing)
  packing = (\s v (l, q) old -> case v of
      Nothing -> (old, Nothing)
      Just x ->
        let j = resize (q .&. 15) :: Unsigned 6
            turned = s == Rotating && q < 1280 && (q `shiftR` 4) .&. 3 == 0
            slots = if turned then 2 * j :> 2 * j + 32 :> 2 * j + 1 :> 2 * j + 33 :> Nil else map (4 * j +) (0 :> 1 :> 2 :> 3 :> Nil)
            new = foldl (\acc (n, y) -> replace n y acc) old (zip slots x)
        in (new, if j == 15 then Just (l, q, new) else Nothing))
    <$> stepNow <*> small <*> smallPlace <*> packer
  packed = snd <$> packing :: Signal dom (Maybe (Unsigned 2, Unsigned 12, Vec 64 (Signed 8)))
  convertedVector = (\rotating pk -> pk >>= \(l, q, bytes) ->
      let p = q `shiftR` 6
          bitOf n = lsb (q `shiftR` n)
      in if not rotating then Just (l, bitOf 4, truncateB (q `shiftR` 5) :: Unsigned 7, bytes)
         else if p < 16 then Just (truncateB p, bitOf 4, (((resize l `shiftL` 2) + truncateB (p `shiftR` 2)) `shiftL` 1) + (if bitOf 5 == 1 then 1 else 0), bytes)
         else Nothing)
    <$> stepRegister (== Rotating) <*> packed
  scaleLane = fst <$> scalePlace
  mantissaWrite = (\o sc (l, b) -> if o then Nothing else (\x -> (l, truncateB b :: Unsigned 7, Converter.mantissa x)) <$> sc)
                  <$> ownScales <*> scales <*> scalePlace :: Signal dom (Maybe (Unsigned 2, Unsigned 7, Unsigned 16))
  powerWrite = (\o sc -> if o then Nothing else sc >>= \x -> if Converter.final x then Just (Converter.power x) else Nothing) <$> ownScales <*> scales

  -- K and V to DRAM, behind the positions before: four beats for each head, and its scale, 16 bits among 32 in a beat.
  keyWrite = (\s pk cache ss ps -> if s /= Rotating then Nothing else pk >>= \(l, q, bytes) ->
      let p = q `shiftR` 6
          g = truncateB (p - 16) :: Unsigned 2
          t = resize ((q `shiftR` 4) .&. 3) :: Address
          base = cache !! (if p >= 20 then 1 else 0 :: Index 4)
      in if p < 16 then Nothing else Just (Write (base + fst (ss !! g) + keyOffset (ps !! l) + t) maxBound (pack (reverse bytes))))
    <$> stepNow <*> packed <*> cacheBase <*> strides <*> places
  scaleWrite = (\s sc (l, b) cache ss ps -> if s /= Rotating then Nothing else sc >>= \x ->
      let g = truncateB (b - 16) :: Unsigned 2
          pl = ps !! l
          small16 = (truncateB (pack (Converter.power x)) :: BitVector 5) ++# (truncateB (pack (Converter.mantissa x)) :: BitVector 11)
          mask = (3 :: BitVector 64) `shiftL` (2 * fromIntegral (entry pl))
          base = cache !! (if b >= 20 then 3 else 2 :: Index 4)
      in if b < 16 then Nothing else Just (Write (base + snd (ss !! g) + scaleOffset pl) mask (pack (repeat small16 :: Vec 32 (BitVector 16)))))
    <$> stepNow <*> scales <*> scalePlace <*> cacheBase <*> strides <*> places

  -- ---------------------------------------------------------------------------------------------------------------------
  -- The gates block: one head of one position per cycle, its factors for the state unit 30 cycles later.

  factorFeed = (\s b (l, _, _, i) -> if s /= Factors || b || l == 4 then Nothing else Just (truncateB l :: Unsigned 2, truncateB i :: Unsigned 5))
               <$> stepNow <*> beginning <*> feeder
  factorInput = (\f bw sw rs vs qs ks -> f >>= \(_, t) ->
      let lowest = truncateB t :: Unsigned 2
          r = rs !! t
          (m, e) = vs
      in Just (Gates.Head (truncateB (bitCoerce (bw !! lowest) :: Unsigned 32)) (truncateB (bitCoerce (sw !! lowest) :: Unsigned 32))
                          (truncateB r, truncateB (r `shiftR` 17)) (m, e) qs ks))
    <$> factorFeed <*> betaWords <*> speedWords <*> rates <*> valueScaleWords' <*> querySquareWords <*> keySquareWords
  factorsOut = gates factorInput
  factorCount = counter (isJust <$> factorsOut) :: Signal dom (Unsigned 8)

  -- ---------------------------------------------------------------------------------------------------------------------
  -- The state unit: the 32 heads one after the other. While a head is in the unit, the next one is loaded from DRAM with its inputs,
  -- and the one before is fetched and written back. Fetching needs a command in the other bank: after the last head, a short one.

  recurring = (\s ok -> s == Recurrence && ok) <$> stepNow <*> settled
  unit = stateUnit (State.Inputs <$> commandNow <*> vectorWriteNow <*> valueWriteNow <*> scalesWriteNow <*> rowWrite <*> stateWrite <*> fetchPlaceNow)
  unitReady = State.ready <$> unit
  issued = counter (isJust <$> commandNow) :: Signal dom (Unsigned 6)
  loaded = counter loadDone :: Signal dom (Unsigned 6)
  prepared = counter inputsDone :: Signal dom (Unsigned 6)
  fetchedCount = counter fetchDone :: Signal dom (Unsigned 6)
  commandNow = (\go r i ld pr fc Start{count} -> if not go || not r then Nothing
      else if i < 32 && ld > i && pr > i && (i < 2 || fc + 1 >= i) then Just (State.Command (slotOf i) (lsb i) (truncateB (count - 1)))
      else if i == 32 && fc >= 31 then Just (State.Command 0 0 0)   -- in the bank of head 28, which is already written back
      else Nothing) <$> recurring <*> unitReady <*> issued <*> loaded <*> prepared <*> fetchedCount <*> setting

  -- Loading: a table may come once the command before it is out, as the head two before has then left its bank.
  loadAllowed = (\go k i -> go && resize k <= i) <$> recurring <*> pieceNumber <*> issued
  stateWrite = (\a r (Reception k i _) -> case (a, r) of
      (Just b, RouteState) -> Just (slotOf (resize k), truncateB i, truncateB (i `shiftR` 2), reverse (bitCoerce b) :: Vec 32 (Signed 16))
      _ -> Nothing) <$> arrived <*> route <*> receiver
  -- The exponents and lengths of 32 rows in a beat go in one row per cycle.
  serialiser = register Nothing ((\a r (Reception k i _) old -> case (a, r) of
      (Just b, RouteRows) -> Just (slotOf (resize k), truncateB (i - 512) :: Unsigned 2, reverse (bitCoerce b) :: Vec 32 (BitVector 16), 0 :: Unsigned 5)
      _ -> case old of
        Just (s, n, es, j) | j /= 31 -> Just (s, n, es, j + 1)
        _ -> Nothing) <$> arrived <*> route <*> receiver <*> serialiser)
  serialiserFree = maybe True (\(_, _, _, j) -> j == 31) <$> serialiser
  rowWrite = fmap (\(s, n, es, j) -> let e = es !! j in ((s, (resize n `shiftL` 5) + resize j), RowScale (unpack (slice d6 d0 e)) (unpack (slice d11 d8 e))))
             <$> serialiser
  loadDone = maybe False (\(_, n, _, j) -> n == 3 && j == 31) <$> serialiser

  -- Inputs of a head: for each position, its blocks of k, q and v from the engine memories; then K and Q element by element, V four
  -- by four, and the factors of the position.
  inputState = register (0, 0) ((\go h i Start{count} (p, c) -> if not go || h >= 32 || h > i then (0, 0)
      else if c /= 163 then (p, c + 1) else if p + 1 == resize count then (0, 0) else (p + 1, 0))
      <$> recurring <*> prepared <*> issued <*> setting <*> inputState) :: Signal dom (Unsigned 2, Unsigned 8)
  inputting = (\go h i -> go && h < 32 && h <= i) <$> recurring <*> prepared <*> issued
  inputsDone = (\on (p, c) Start{count} -> on && c == 163 && p + 1 == resize count) <$> inputting <*> inputState <*> setting
  inputAddress = (\h (_, c) -> case c of
      0 -> 16 + resize (h `shiftR` 1)
      1 -> resize (h `shiftR` 1)
      _ -> 32 + resize h) <$> prepared <*> inputState :: Signal dom (Unsigned 7)
  blockOf = (\(p, _) vs -> vs !! p) <$> inputState1 <*> wholeVectors
  inputState1 = pipe (0, 0) inputState
  keyBlock = register (repeat 0) ((\on v old -> if on then v else old) <$> loading 0 <*> blockOf <*> keyBlock)
  queryBlock = register (repeat 0) ((\on v old -> if on then v else old) <$> loading 1 <*> blockOf <*> queryBlock)
  valueBlock = register (repeat 0) ((\on v old -> if on then v else old) <$> loading 2 <*> blockOf <*> valueBlock)
  -- Which block is loaded, decided a cycle ahead in a register that Vivado copies: each one enables 1,024 bits.
  loading n = annotate (StringAttr "max_fanout" "64" :> Nil) (register False ((\on (_, c) -> on && c == n) <$> inputting <*> inputState))
  side = lsb <$> prepared
  vectorWriteNow = (\on h (p, c) ks qs -> if not on || c < 3 || c > 130 then Nothing else
      let r = truncateB (c - 3) :: Unsigned 7 in Just (State.VectorWrite (lsb h, p, r) (ks !! r) (qs !! r)))
    <$> inputting <*> prepared <*> inputState <*> keyBlock <*> queryBlock
  valueWriteNow = (\on h (p, c) vs -> if not on || c < 131 || c > 162 then Nothing else
      let n = truncateB (c - 131) :: Unsigned 5 in Just (State.ValueWrite (lsb h, p, n) ((unconcat d4 vs :: Vec 32 (Vec 4 (Signed 8))) !! n)))
    <$> inputting <*> prepared <*> inputState <*> valueBlock
  scalesWriteNow = (\on (p, c) sd ts -> if on && c == 163 then Just ((sd, p), ts) else Nothing)
    <$> inputting <*> inputState <*> side <*> headScales
  headScales = asyncRam d128 ((\(p, _) h -> (resize p `shiftL` 5) + resize h :: Unsigned 7) <$> inputState <*> prepared)
                 ((\f n -> (\x -> (truncateB n :: Unsigned 7, x)) <$> f) <$> factorsOut <*> factorCount)

  -- Results of a head, position after position, into the first half; the short command at the end has none worth keeping.
  resultNumber = register 0 ((\c r n -> if isJust c then 0 else if isJust r then n + 1 else n) <$> commandNow <*> (State.result <$> unit) <*> resultNumber) :: Signal dom (Unsigned 7)
  recurrenceWrite = (\go r n i -> if not go || i == 33 then Nothing else r >>= \(q, v) ->
      Just (False, truncateB (n `shiftR` 5), (resize (i - 1) `shiftL` 5) + resize q, v))
    <$> recurring <*> (State.result <$> unit) <*> resultNumber <*> issued

  -- Fetching a head once the command after it is out: 512 places, each 4 cycles later a beat of the state, and every 32 rows a beat of
  -- their exponents and lengths.
  fetchPosition = register 0 ((\b f a n -> if b || f then 0 else if a then n + 1 else n) <$> beginning <*> fetchDone <*> fetching <*> fetchPosition) :: Signal dom (Unsigned 10)
  fetching = (\go fc i n ok -> go && fc < 32 && resize i >= (resize fc + 2 :: Unsigned 7) && n < 512 && ok) <$> recurring <*> fetchedCount <*> issued <*> fetchPosition <*> room
  fetchPlaceNow = (\fc n -> (slotOf fc, truncateB n, truncateB (n `shiftR` 2))) <$> fetchedCount <*> fetchPosition
  fetchedPlace = delayLine d4 Nothing ((\a fc n -> if a then Just (fc, n) else Nothing) <$> fetching <*> fetchedCount <*> fetchPosition)
  fetchDone = maybe False ((== 511) . snd) <$> fetchedPlace
  rowEntries = register (repeat 0) ((\f (_, scale) old -> case f of
      Just (_, n) | n .&. 3 == 3 -> replace (truncateB (n `shiftR` 2) :: Unsigned 5) (rowEntry scale) old
      _ -> old) <$> fetchedPlace <*> (State.fetched <$> unit) <*> rowEntries)
  rowEntry RowScale{power, extent} = pack (resize extent :: Unsigned 8) ++# pack (resize power :: Signed 8)
  tableAt sb h = sb + (resize h `shiftL` 9) + (resize h `shiftL` 2)
  stateBeatWrite = (\f (vs, _) sb -> f >>= \(h, n) -> Just (Write (tableAt sb h + resize n) maxBound (pack (reverse vs))))
                   <$> fetchedPlace <*> (State.fetched <$> unit) <*> stateBase
  rowBeatWrite = (\f (_, scale) es sb -> f >>= \(h, n) -> if n .&. 127 /= 127 then Nothing else
      Just (Write (tableAt sb h + 512 + resize (n `shiftR` 7)) maxBound (pack (reverse (replace (31 :: Index 32) (rowEntry scale) es)))))
    <$> fetchedPlace <*> (State.fetched <$> unit) <*> rowEntries <*> stateBase

  -- x after the layer, four groups to a beat.
  finalResults = (\s r -> if s == Final then r else Nothing) <$> stepNow <*> results
  hiddenBeats = register (repeat (repeat 0)) ((\r (_, q) old -> maybe old (\(v, _) -> replace (truncateB q :: Unsigned 2) v old) r) <$> finalResults <*> resultPlace <*> hiddenBeats)
  hiddenWrite = (\r (l, q) b ps -> r >>= \(v, _) -> if truncateB q /= (3 :: Unsigned 2) then Nothing else
      Just (Write (hidden (ps !! l) + resize (q `shiftR` 2)) maxBound (pack (reverse (concat (init b :< v))))))
    <$> finalResults <*> resultPlace <*> hiddenBeats <*> places

  -- ---------------------------------------------------------------------------------------------------------------------
  -- The 20 best words of each position: a row of the word table gives the value of its word for the four positions.

  wordRow = counter ((\s r -> s == Product Words && isJust r) <$> stepNow <*> rowResults) :: Signal dom (Unsigned 18)
  best = bundle (map list (indicesI :: Vec 4 (Index 4)))
   where
    list i = candidates ((\b s -> b && s == Product Words) <$> beginning <*> stepNow)
                        ((\s r n Start{count} -> if s /= Product Words || fromIntegral i >= count then Nothing
                            else (\v -> Candidate n (saturated (v !! i))) <$> r) <$> stepNow <*> rowResults <*> wordRow <*> setting)

  -- ---------------------------------------------------------------------------------------------------------------------
  -- Writes wait in a queue. Registers first: the addresses are calculated in the cycle before.

  firstWrite = register Nothing ((\a b c d -> a <|> b <|> c <|> d) <$> keyWrite <*> hiddenWrite <*> historyWrite <*> stateBeatWrite)
  secondWrite = register Nothing ((<|>) <$> scaleWrite <*> rowBeatWrite)
  (writes, queued, writesDone) = writeQueue firstWrite secondWrite (writeAccepted memory)

  -- ---------------------------------------------------------------------------------------------------------------------
  -- When a step is finished

  lanes = lanesOf <$> setting
  finishedNow = (\s received spare rows sc vc rc wd vis sq fac (i, fc, r) n (wr, st) -> case s of
      Idle -> False
      Constants -> received && spare
      Reading -> received && spare
      FirstNorm -> sc == resize (20 * n) && vc == resize narrow * n
      SecondNorm -> sc == resize (20 * n) && vc == resize narrow * n
      HeadNorm -> rc == 1280 * n
      Rotating -> sc == resize (24 * n) && vc == 1536 * n
      Waiting -> wd && vis
      Attending -> rows == 1024 * n
      Attended -> sc == resize (32 * n) && vc == 1024 * n
      Convolving -> sc == resize (64 * n) && vc == 2048 * n && sq == resize (64 * n)
      Gates -> rc == 16 * n
      Factors -> resize fac == 32 * n
      Recurrence -> i == 33 && fc == 32 && r && wd
      GroupNorm -> rc == 1024 * n
      Weighting -> sc == resize (32 * n) && vc == 1024 * n
      Residual -> rc == resize narrow * n
      Gating -> sc == resize (72 * n) && vc == resize wide * n
      Product Words -> wr == wordCount st
      Product m -> rows == rowCount m
      Final -> rc == resize narrow * n && wd
      Settling -> wd && vis
      WordReading -> received && spare
      LastNorm -> sc == resize (20 * n) && vc == resize narrow * n)
    <$> stepNow <*> allReceived <*> splitterFree <*> rowCounter <*> scaleCount <*> smallCount <*> resultCount <*> writesDone
        <*> written memory <*> squareCount <*> factorCount <*> bundle (issued, fetchedCount, unitReady) <*> lanes
        <*> bundle (wordRow, setting)

-- | The language decoder alone, to measure its size and speed with Vivado: a register on every port, as in the encoder.
{-# ANN languageTop
  (Synthesize
    { t_name   = "language"
    , t_inputs = [ PortName "clk", PortName "rst", PortName "en", PortName "start"
                 , PortName "burst_accepted", PortName "incoming", PortName "write_accepted", PortName "written" ]
    , t_output = PortProduct "" [ PortName "progress", PortName "burst", PortName "taken", PortName "write_request", PortName "best" ]
    }) #-}
{-# OPAQUE languageTop #-}
languageTop
  :: Clock System -> Reset System -> Enable System
  -> Signal System (Maybe Start)
  -> Signal System Bool -> Signal System (Maybe Beat) -> Signal System Bool -> Signal System Bool
  -> (Signal System Progress, Signal System (Maybe Burst), Signal System Bool, Signal System (Maybe Write), Signal System Best)
languageTop = exposeClockResetEnable $ \s a i w v ->
  let (progress, Requests b t r, words') = layers (register Nothing s) (Memory (register False a) (register Nothing i) (register False w) (register False v))
  in (register (Progress Idle 0) progress, register Nothing b, register False t, register Nothing r, register (repeat (repeat Nothing)) words')

-- | The language decoder for Verilator, with the memory of tools/language-simulator.cpp: no registers on the ports, so that the memory
-- sees the same signals as in the test in Haskell. The step is 0 when idle. The best words of the four positions come one after the
-- other.
{-# ANN languageSimulationTop
  (Synthesize
    { t_name   = "language_simulation"
    , t_inputs = [ PortName "clk", PortName "rst", PortName "en", PortName "start"
                 , PortName "burst_accepted", PortName "incoming", PortName "write_accepted", PortName "written" ]
    , t_output = PortProduct "" [ PortName "step", PortName "layer", PortName "burst", PortName "taken", PortName "write_request", PortName "best" ]
    }) #-}
{-# OPAQUE languageSimulationTop #-}
languageSimulationTop
  :: Clock System -> Reset System -> Enable System
  -> Signal System (Maybe Start)
  -> Signal System Bool -> Signal System (Maybe Beat) -> Signal System Bool -> Signal System Bool
  -> ( Signal System Step, Signal System (Unsigned 6), Signal System (Maybe Burst), Signal System Bool, Signal System (Maybe Write)
     , Signal System (Vec 80 (Maybe Candidate)) )
languageSimulationTop = exposeClockResetEnable $ \s a i w v ->
  let (progress, Requests b t r, words') = layers s (Memory a i w v)
  in (step <$> progress, layer <$> progress, b, t, r, concat <$> words')
