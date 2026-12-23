-- | The layers of the language part: runs the order of work of doc/language-order.md on the blocks, with the memories between
-- them, for a pass of one to four positions. The software only starts a pass and says where things lie in DRAM.
--
-- > DRAM -> engine -> wide memory -> vector unit -> INT8 converter -> engine memories
-- >    \-> attention unit -/       \-> hidden memory, DRAM            \-> K and V to DRAM
--
-- Every layer has its MLP: x is normalised and goes through gate and up; SiLU(gate) times up goes through down, and x plus the
-- result goes back to DRAM. A normal attention layer comes first: Q (with its gate), K and V; the norms of their heads; the
-- rotation; K and V into DRAM behind the positions before; attention of each position to itself and the positions before;
-- times sigmoid(gate); o; plus x. The linear attention of the other layers follows.
module OpenVLM.Language.Layers
  ( Start(..), Step(..), Matrix(..), Progress(..), linearBeats, normalBeats, layers
  ) where

import Clash.Annotations.SynthesisAttributes (Attr(StringAttr), annotate)
import Clash.Prelude
import Data.Maybe (fromMaybe, isJust)
import OpenVLM.Attention.Scores (KeyScale(KeyScale), QueryScale)
import qualified OpenVLM.Attention.Scores as Scores
import OpenVLM.Attention.Unit (HeadBeat(..), attention)
import qualified OpenVLM.Attention.Unit as Attention
import OpenVLM.Converter (converter)
import qualified OpenVLM.Converter as Converter
import OpenVLM.Encoder.VectorUnit (Function(..), Operation(..), Size(..), vectorUnit)
import qualified OpenVLM.Encoder.VectorUnit as Vector
import OpenVLM.Engine (Beat, Mode(..), Row(..), engine)
import qualified OpenVLM.Engine as Engine
import OpenVLM.Memory (Address, Memory(..), Reception(..), Requests(..), Write(..), reader, writeQueue)

-- | Where things lie. Weights: one block for each layer, of 'linearBeats' or 'normalBeats', in the order of the model: three linear
-- layers, then a normal one. x: 160 beats for each position. cos and sin: 4 beats for each position. K and V: for each normal layer
-- and each of its 4 heads, 4 beats for each position; their scales 16 bits each, 32 in a beat. Positions: at most 1,024.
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
  } deriving (Generic, NFDataX, Show, Eq)

-- | Weights of a linear layer and of a normal attention layer, in beats.
linearBeats, normalBeats :: Address
linearBeats = 966669
normalBeats = 917857

data Matrix = Query | Key | Value | Output | Gate | Up | Down
  deriving (Generic, NFDataX, Show, Eq)

-- | Where the work is, for the software and for tests.
data Progress = Progress
  { step  :: Step
  , layer :: Unsigned 6
  } deriving (Generic, NFDataX, Show, Eq)

data Step
  = Idle
  | Constants     -- ^ exponents of the matrices and the norms of the layer
  | Reading       -- ^ x and the angles of the positions
  | FirstNorm     -- ^ RMSNorm before attention, to INT8
  | HeadNorm      -- ^ the norms of the heads of Q and K, back into the wide memory
  | Rotating      -- ^ the first 64 values of each head of Q and K; Q to the engine memories, K and V to DRAM
  | Waiting       -- ^ until K and V are visible in DRAM
  | Attending
  | Attended      -- ^ attention times sigmoid(gate), to INT8
  | Residual      -- ^ o + x, to the hidden memory
  | SecondNorm    -- ^ RMSNorm before the MLP, to INT8
  | Product Matrix
  | Gating        -- ^ SiLU(gate) times up, to INT8
  | Final         -- ^ down + x, to DRAM
  | Settling      -- ^ until all writes are visible
  deriving (Generic, NFDataX, Show, Eq)

type Group = Vec 4 (Signed 32)

data Destination = ToHidden | ToWeights | ToAngles
  deriving (Generic, NFDataX, Show, Eq)

data Route = RouteNowhere | RouteExponents | RouteSplit Destination (Unsigned 12) | RouteEngine | RouteKeyScales | RouteValueScales | RouteHead
  deriving (Generic, NFDataX, Show, Eq)

-- | What the vector unit does with the words it is given, one cycle after their address.
data Tag
  = Plain Operation
  | Copying            -- ^ the values unchanged
  | Capturing          -- ^ keep the first word of a pair for the rotation
  | First              -- ^ rotate the first halves of a pair, keep the second word
  | CapturingSecond    -- ^ rotate the second halves, and keep the first word of the next pair
  | Second             -- ^ rotate the second halves, without reading
  deriving (Generic, NFDataX, Show, Eq)

data Source = FromHidden | FromFirst | FromSecond
  deriving (Generic, NFDataX, Show, Eq)

data Issue = Issue
  { lane    :: Unsigned 2
  , tag     :: Tag
  , source  :: Source         -- ^ of the values
  , word    :: Unsigned 12    -- ^ in the first half of the wide memory, and in the hidden memory
  , other   :: Unsigned 12    -- ^ in the second half
  , bank    :: Unsigned 2     -- ^ of the second half
  , weight  :: Unsigned 12    -- ^ of a norm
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

layers
  :: forall dom. HiddenClockResetEnable dom
  => Signal dom (Maybe Start)   -- ^ ignored while busy
  -> Memory dom
  -> (Signal dom Progress, Requests dom)
layers start memory = (uncurry Progress <$> state, Requests bursts taken' writes)
 where
  pipe :: NFDataX a => a -> Signal dom a -> Signal dom a
  pipe = delay

  -- ---------------------------------------------------------------------------------------------------------------------
  -- Sequencer: the steps, one after the other

  setting = register (Start 0 1 0 1 32 0 0 0 0 0 0 0) ((\s st old -> if st == Idle then fromMaybe old s else old) <$> start <*> stepNow <*> setting)

  state :: Signal dom (Step, Unsigned 6)
  state = register (Idle, 0) nextState
  nextState = transition <$> state <*> start <*> done <*> setting
  stepNow = fst <$> state
  layerNow = snd <$> state

  transition (s, l) starting finished Start{firstLayer, layerCount} = case s of
    Idle -> case starting of
      Just Start{firstLayer = f} -> (Constants, f)
      Nothing -> (s, l)
    _ | not finished -> (s, l)
    Constants      -> (Reading, l)
    Reading        -> (if linear l then SecondNorm else FirstNorm, l)
    FirstNorm      -> (Product Query, l)
    Product Query  -> (Product Key, l)
    Product Key    -> (Product Value, l)
    Product Value  -> (HeadNorm, l)
    HeadNorm       -> (Rotating, l)
    Rotating       -> (Waiting, l)
    Waiting        -> (Attending, l)
    Attending      -> (Attended, l)
    Attended       -> (Product Output, l)
    Product Output -> (Residual, l)
    Residual       -> (SecondNorm, l)
    SecondNorm     -> (Product Gate, l)
    Product Gate   -> (Product Up, l)
    Product Up     -> (Gating, l)
    Gating         -> (Product Down, l)
    Product Down   -> (Final, l)
    Final          -> (Settling, l)
    Settling       -> if l + 1 == firstLayer + layerCount then (Idle, 0) else (Constants, l + 1)

  -- The first cycle of every step; counters of a step start from 0 there. Whether a step is finished is known a cycle late.
  beginning = register False ((/=) <$> state <*> nextState)
  finishedLate = register False finishedNow
  beginningLate = register False beginning
  done = (\b bl f w m -> not b && not bl && f && not (isJust w) && not (isJust m))
         <$> beginning <*> beginningLate <*> finishedLate <*> vectorLanding <*> mantissaLanding
  counter :: KnownNat n => Signal dom Bool -> Signal dom (Unsigned n)
  counter event = n where n = register 0 ((\b e x -> if b then 0 else if e then x + 1 else x) <$> beginning <*> event <*> n)

  -- Where the weights of the present layer begin: the sizes of the layers before, added up as the layers go. The same for K and V
  -- of the present normal layer: keys, values, their scales. At the start, the setting that arrives, not the one in the register.
  layerBase = register 0 ((\st new s fin (_, l) b -> case s of
      Idle -> weightsAt (fromMaybe st new)
      Settling | fin -> b + (if linear l then linearBeats else normalBeats)
      _ -> b) <$> setting <*> start <*> stepNow <*> done <*> state <*> layerBase)
  cacheBase = register (repeat 0) ((\st new s fin (_, l) b -> case s of
      Idle -> let Start{keysAt, valuesAt, keyScalesAt, valueScalesAt} = fromMaybe st new in keysAt :> valuesAt :> keyScalesAt :> valueScalesAt :> Nil
      Settling | fin && not (linear l) -> zipWith (+) b (layerStrides st)
      _ -> b) <$> setting <*> start <*> stepNow <*> done <*> state <*> cacheBase) :: Signal dom (Vec 4 Address)
  layerStrides Start{context} = let c = resize context :: Address in (c `shiftL` 4) :> (c `shiftL` 4) :> (c `shiftR` 3) :> (c `shiftR` 3) :> Nil
  -- Where each of the 4 heads begins, among K and V and among their scales.
  strides = register (repeat (0, 0)) ((\Start{context} -> map (\g -> let c = resize context :: Address in (fromIntegral g * (c `shiftL` 2), fromIntegral g * (c `shiftR` 5)))
                                                              (indicesI :: Vec 4 (Index 4))) <$> setting) :: Signal dom (Vec 4 (Address, Address))
  -- Where the values of each position lie, calculated ahead in a register.
  places = register (repeat (Place 0 0 0 0 0)) ((\Start{first, hiddenAt, anglesAt} -> map (\l ->
      let p = resize first + fromIntegral l :: Address
      in Place (hiddenAt + 160 * p) (anglesAt + 4 * p) (p `shiftL` 2) (p `shiftR` 5) (truncateB p)) (indicesI :: Vec 4 (Index 4))) <$> setting)

  -- ---------------------------------------------------------------------------------------------------------------------
  -- Reading from DRAM: every step reads a list of pieces.

  piece :: Step -> Start -> Address -> Unsigned 6 -> Vec 4 Place -> Vec 4 Address -> Vec 4 (Address, Address) -> Unsigned 7 -> Maybe (Address, Unsigned 18)
  piece s Start{first, count} base l ps cache ss k = case s of
    Constants | k == 0 -> Just (base, 1)
              | k == 1 -> Just (base + 1, 320)           -- the norms before attention and before the MLP
              | k == 2 && not (linear l) -> Just (base + 321, 32)   -- q_norm and k_norm
    Reading | k < 2 * resize count -> Just (if even k then (hidden lanePlace, 160) else (angles lanePlace, 4))
    Product m | k == 0 -> Just (base + matrixAt m, rowLength m)
    -- For each position and each head of K and V: scales of K, of V, then K and V up to that position.
    Attending | k < 16 * resize count -> Just (case k .&. 3 of
                  0 -> (cache !! (2 :: Index 4) + snd stride, scaleLength)
                  1 -> (cache !! (3 :: Index 4) + snd stride, scaleLength)
                  2 -> (cache !! (0 :: Index 4) + fst stride, keyLength)
                  _ -> (cache !! (1 :: Index 4) + fst stride, keyLength))
    _ -> Nothing
   where
    lanePlace = ps !! (truncateB (k `shiftR` 1) :: Unsigned 2)
    stride = ss !! (truncateB (k `shiftR` 2) :: Unsigned 2)
    visible = resize first + resize (k `shiftR` 4) + 1 :: Unsigned 18
    scaleLength = (visible + 31) `shiftR` 5
    keyLength = visible `shiftL` 2
    mlpAt = if linear l then 364045 else 315233
    matrixAt m = case m of
      Query -> 353
      Key -> 180577
      Value -> 203105
      Output -> 225633
      Gate -> mlpAt
      Up -> mlpAt + 202752
      Down -> mlpAt + 405504
  rowCount :: Matrix -> Unsigned 14
  rowCount m = case m of { Query -> 8192; Key -> 1024; Value -> 1024; Output -> 2560; Down -> 2560; _ -> 9216 }
  rowLength :: Matrix -> Unsigned 18
  rowLength m = case m of { Query -> 180224; Key -> 22528; Value -> 22528; Output -> 89600; Down -> 197120; _ -> 202752 }
  pieceNow k = piece <$> stepNow <*> setting <*> layerBase <*> layerNow <*> places <*> cacheBase <*> strides <*> k

  (bursts, receiver, _) = reader beginning beginningLate pieceNow (burstAccepted memory) taken'
  pieceNumber = pieceAt <$> receiver
  allReceived = (\b r -> not b && pieceLength r == 0) <$> beginning <*> receiver

  elementsOf :: Beat -> Vec 16 (Signed 32)
  elementsOf b = reverse (bitCoerce b)
  groupsOf :: Beat -> Vec 4 Group
  groupsOf = unconcat d4 . elementsOf

  -- Where the incoming beat goes, decided a cycle ahead in a register.
  arriving = incoming memory
  route = register RouteNowhere ((\s b t (Reception k i n) -> if b then routeOf s 0 0 else if not t then routeOf s k i
                                                               else if i + 1 == n then routeOf s (k + 1) 0 else routeOf s k (i + 1))
                                 <$> stepNow <*> beginning <*> taken' <*> receiver)
  routeOf :: Step -> Unsigned 7 -> Unsigned 18 -> Route
  routeOf s k i = case s of
    Constants | k == 0 -> RouteExponents
              | k == 1 -> RouteSplit ToWeights (resize i * 4)
              | otherwise -> RouteSplit ToWeights (1280 + resize i * 4)
    Reading | even k -> RouteSplit ToHidden (resize i * 4)
            | otherwise -> RouteSplit ToAngles (resize i * 4)
    Product _ -> RouteEngine
    Attending -> case k .&. 3 of { 0 -> RouteKeyScales; 1 -> RouteValueScales; _ -> RouteHead }
    _ -> RouteNowhere
  lanePiece = (\k -> truncateB (k `shiftR` 1)) <$> pieceNumber :: Signal dom (Unsigned 2)

  taken' = (\a r room' ready' -> isJust a && case r of
      RouteSplit _ _ -> room'
      RouteHead -> ready'
      RouteNowhere -> False
      _ -> True) <$> arriving <*> route <*> splitterFree <*> (Attention.ready <$> attended)
  arrived = (\t a -> if t then a else Nothing) <$> taken' <*> arriving
  arrivedAt r = (\a x -> if x == r then a else Nothing) <$> arrived <*> route

  -- A beat of 32-bit values goes into a memory one group per cycle.
  splitter :: Signal dom (Maybe (Destination, Unsigned 2, Unsigned 12, Vec 4 Group, Index 4))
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
  -- The norm before attention in words 0 to 639, the one before the MLP in 640 to 1,279, q_norm and k_norm in 1,280 to 1,407.
  weightWords = blockRam (replicate (SNat @1408) (repeat 0)) readWeight (fmap (\(_, w, g) -> (w, g)) <$> splitOf ToWeights)
  -- cos and sin of four positions, 16 words each.
  angleWords = blockRam (replicate d64 (repeat 0)) readAngle
                        (fmap (\(l, w, g) -> (resize l * 16 + resize (truncateB w :: Unsigned 4) :: Unsigned 6, g)) <$> splitOf ToAngles) :: Signal dom Group
  -- x of four positions. Written from DRAM or by the residual addition.
  hiddenWords = map (\n -> blockRam (replicate d640 (repeat 0)) readHidden
                       ((\s r -> case s of
                           Just (l, w, g) -> if l == fromIntegral n then Just (truncateB w, g) else Nothing
                           Nothing -> r >>= \(l, w, g) -> if l == fromIntegral n then Just (w, g) else Nothing) <$> splitOf ToHidden <*> residualWrite))
                    (indicesI :: Vec 4 (Index 4))

  -- Results of a matrix: one row gives a value for each of four positions; four rows make a word of each position. Results of
  -- attention: one element of each of the four query heads of a round; four elements make a word of each head.
  -- Q, o, gate and down go to the first half, K, V, up and attention to the second, so that two words can be read at once.
  rowCounter = counter (isJust <$> rowResults) :: Signal dom (Unsigned 14)
  rowResults = (\s r a -> case s of { Attending -> snd <$> a; Product _ -> r; _ -> Nothing })
               <$> stepNow <*> (Engine.outputs <$> engineResults) <*> (Attention.results <$> attended)
  rowBuffer = register (repeat (repeat 0)) ((\r n old -> maybe old (\v -> replace (truncateB n :: Unsigned 2) v old) r) <$> rowResults <*> rowCounter <*> rowBuffer)
                :: Signal dom (Vec 4 (Vec 4 (Signed 32)))
  rowOffset = (\s -> if s == Product Value then 256 else 0) <$> stepNow :: Signal dom (Unsigned 12)
  wideWrite = (\r n b o -> r >>= \v -> if truncateB n == (3 :: Unsigned 2) then Just (truncateB (n `shiftR` 2) + o, transpose (init b :< v)) else Nothing)
              <$> rowResults <*> rowCounter <*> rowBuffer <*> rowOffset
  toSecond = (`elem` (Product Key :> Product Value :> Product Up :> Attending :> Nil)) <$> stepNow
  half h = map (\n -> blockRam (replicate (SNat @2304) (repeat 0)) (if h then readSecond else readFirst)
                 (entryOf h (fromIntegral n) <$> wideWrite <*> toSecond <*> normWrite))
               (indicesI :: Vec 4 (Index 4))
  entryOf :: Bool -> Unsigned 2 -> Maybe (Unsigned 12, Vec 4 Group) -> Bool -> Maybe (Bool, Unsigned 2, Unsigned 12, Group) -> Maybe (Unsigned 12, Group)
  entryOf h n w s nw = case w of
    Just (a, ws) | s == h -> Just (a, ws !! n)
    _ -> case nw of
      Just (h', l, a, g) | h' == h && l == n -> Just (a, g)
      _ -> Nothing
  firstWords = half False
  secondWords = half True

  -- INT8 inputs of the engine: for each position two halves of 64 values per block of 128, and a mantissa per block. During
  -- attention, Q instead: lane h holds query head h of each round, a head in two blocks.
  vectorLanding = register Nothing convertedVector
  mantissaLanding = register Nothing mantissaWrite
  halves = map (\n -> map (\h -> blockRam (replicate d72 (repeat 0)) engineAddress
                   ((\w -> w >>= \(l, h', a, v) -> if l == fromIntegral n && h' == h then Just (a, v) else Nothing) <$> vectorLanding))
                   (0 :> 1 :> Nil)) (indicesI :: Vec 4 (Index 4))
  mantissaWords = map (\n -> pipe 0 (asyncRam d72 engineRequest
                     ((\w -> w >>= \(l, b, m) -> if l == fromIntegral n then Just (b, m) else Nothing) <$> mantissaLanding))) (indicesI :: Vec 4 (Index 4))
  vectorPowers = register (repeat 0) ((\p l old -> maybe old (\e -> replace l e old) p) <$> powerWrite <*> scaleLane <*> vectorPowers)
                   :: Signal dom (Vec 4 (Signed 6))

  -- ---------------------------------------------------------------------------------------------------------------------
  -- Engine and attention

  matrixNow = (\case { Product m -> m; _ -> Gate }) <$> stepNow
  -- In a register: it changes only when a step begins, and no beat comes then.
  engineRow = register (Row Weights 2 20) ((\s m -> case s of
      Attending -> Row KeyQuery 0 4
      _ -> case m of { Down -> Row Weights 5 72; Output -> Row Weights 3 32; _ -> Row Weights 2 20 }) <$> stepNow <*> matrixNow)
  exponentOf :: Unsigned 6 -> Matrix -> Index 8
  exponentOf l m
    | linear l = case m of { Gate -> 5; Up -> 6; _ -> 7 }
    | otherwise = case m of { Query -> 0; Key -> 1; Value -> 2; Output -> 3; Gate -> 4; Up -> 5; Down -> 6 }
  amounts = (\l m es ps -> map (\p -> fromIntegral (extend p - (es !! exponentOf l m) :: Signed 8)) ps)
            <$> layerNow <*> matrixNow <*> exponents <*> vectorPowers
  engineBeats = (\s a k -> case s of { Attending -> k; Product _ -> a; _ -> Nothing }) <$> stepNow <*> arrivedAt RouteEngine <*> (Attention.keys <$> attended)
  (engineRequest, engineResults) = engine engineRow engineBeats engineVectors (bundle mantissaWords) amounts
  -- Q times K reads the two blocks of the round's heads, a half of a block for each beat of K.
  engineAddress = (\s r q -> if s == Attending then (resize q `shiftL` 1) + (r `shiftR` 1) else r) <$> stepNow <*> engineRequest <*> roundNow
  wholeVectors = map (\hs -> (++) <$> head hs <*> last hs) halves
  half1 = pipe 0 (lsb <$> engineRequest)
  -- One bit in a register, decided a cycle ahead, and copied by Vivado: it chooses between 5,120 bits.
  attendingLate = annotate (StringAttr "max_fanout" "64" :> Nil) (register False ((== Attending) <$> stepNow))
  engineVectors = (\attending h vs -> if not attending then unconcat d2 vs else
                     let part v = if h == 0 then takeI v else dropI v :: Vec 64 (Signed 8)
                         pair a b = part (vs !! (a :: Index 4)) ++ part (vs !! (b :: Index 4))
                     in (pair 0 1 :> repeat 0 :> Nil) :> (pair 2 3 :> repeat 0 :> Nil) :> Nil)
                  <$> attendingLate <*> half1 <*> bundle wholeVectors

  -- A round: the four query heads of one position that share a head of K and V. Rounds follow position after position.
  roundNow = counter ((\t r (Reception k i n) -> t && r == RouteHead && k .&. 3 == 3 && i + 1 == n) <$> taken' <*> route <*> receiver) :: Signal dom (Unsigned 4)
  -- Scales of K and V of the present round, from small memories: 32 in a beat.
  scaleMemory r = asyncRam d32 ((\x -> truncateB (beatAt x `shiftR` 7)) <$> receiver) ((\a x -> (\b -> (truncateB (beatAt x) :: Unsigned 5, b)) <$> a) <$> arrivedAt r <*> receiver)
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
  attended = attention (pure Scores.Elements256) ((!!) <$> queryScales <*> roundNow) headBeat (Engine.sums <$> engineResults)

  -- ---------------------------------------------------------------------------------------------------------------------
  -- Vector unit: words from the memories, one group per cycle, lane after lane

  -- Lane, phase, part, number. A lane of 4 means the step has issued everything. Parts are heads: 16 of Q, 4 of K, 4 of V.
  feeder :: Signal dom (Unsigned 3, Unsigned 2, Unsigned 5, Unsigned 12)
  feeder = register (0, 0, 0, 0) (nextFeed <$> beginning <*> stepNow <*> setting <*> feeder <*> (Vector.ready <$> vectorOut) <*> room)
  issue = (\b s f ok -> if b then Nothing else feederIssue s f ok) <$> beginning <*> stepNow <*> feeder <*> room
  room = (< 24) <$> queued

  nextFeed b s Start{count} (l, ph, p, i) r ok
    | b = (0, 0, 0, 0)
    | l == 4 = (l, ph, p, i)
    | otherwise = case s of
        FirstNorm -> norm narrow following
        SecondNorm -> norm narrow following
        HeadNorm -> norm 64 (if p == 19 then following else (l, 0, p + 1, 0))
        Rotating | not ok -> (l, ph, p, i)
                 | ph == 0 -> if i == 16 then (l, 1, p, 16) else (l, 0, p, i + 1)
                 | i /= 63 -> (l, 1, p, i + 1)
                 | p == 23 -> following
                 | otherwise -> (l, if p < 19 then 0 else 1, p + 1, 0)   -- heads of V are not rotated
        Gating -> plain wide
        Attended -> plain 1024
        Residual -> plain narrow
        Final | not ok -> (l, ph, p, i)
              | otherwise -> plain narrow
        _ -> (l, ph, p, i)
   where
    following = if l + 1 == resize count then (4, 0, 0, 0) else (l + 1, 0, 0, 0)
    plain n = if i == n - 1 then following else (l, 0, p, i + 1)
    norm n after = case ph of
      0 -> if i == n - 1 then (l, 1, p, 0) else (l, 0, p, i + 1)
      1 -> if i < 5 then (l, 1, p, i + 1) else if r then (l, 2, p, 0) else (l, 1, p, i)
      _ -> if i == n - 1 then after else (l, 2, p, i + 1)
  feederIssue s (l, ph, p, i) ok
    | l == 4 = Nothing
    | otherwise = case s of
        FirstNorm -> norm 0
        SecondNorm -> norm narrow
        HeadNorm -> case ph of
          0 -> Just (onHead (Plain (Measurement Elements256)) i (i == 63))
          1 -> Nothing
          _ -> Just ((onHead (Plain Normalisation) i (i == 63)) { weight = 1280 + (if p < 16 then 0 else 64) + i })
        Rotating | not ok -> Nothing
                 | ph == 0 -> Just (rotation i)
                 | otherwise -> Just (onHead Copying i False)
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
  readWeight = maybe 0 weight <$> issue
  readAngle = maybe 0 (\x -> resize (lane x) * 16 + resize (angle x)) <$> issue :: Signal dom (Unsigned 6)
  first1 = (\is vs -> maybe (repeat 0) (\x -> vs !! lane x) is) <$> issue1 <*> bundle firstWords
  second1 = (\is vs -> maybe (repeat 0) (\x -> vs !! bank x) is) <$> issue1 <*> bundle secondWords
  hidden1 = (\is vs -> maybe (repeat 0) (\x -> vs !! lane x) is) <$> issue1 <*> bundle hiddenWords
  data1 = (\is f s h -> case source <$> is of { Just FromFirst -> f; Just FromSecond -> s; _ -> h }) <$> issue1 <*> first1 <*> second1 <*> hidden1
  pairA = register (repeat 0) ((\is w old -> case tag <$> is of { Just Capturing -> w; Just CapturingSecond -> w; _ -> old }) <$> issue1 <*> data1 <*> pairA)
  pairB = register (repeat 0) ((\is w old -> case tag <$> is of { Just First -> w; _ -> old }) <$> issue1 <*> data1 <*> pairB)
  groups = (\is d f s h a b wt turns -> is >>= \x ->
      let zero = repeat 0
          firsts p q = p !! (0 :: Index 4) :> q !! (0 :: Index 4) :> p !! (1 :: Index 4) :> q !! (1 :: Index 4) :> Nil
          seconds p q = p !! (2 :: Index 4) :> q !! (2 :: Index 4) :> p !! (3 :: Index 4) :> q !! (3 :: Index 4) :> Nil
          rotated v = Just (Vector.Group Rotation v turns zero 0 False)
      in case tag x of
        Plain (Measurement n) -> Just (Vector.Group (Measurement n) d zero zero 0 (closing x))
        Plain Normalisation   -> Just (Vector.Group Normalisation d wt zero 0 (closing x))
        Plain (Gated g)       -> Just (Vector.Group (Gated g) f s zero 0 (closing x))
        Plain o               -> Just (Vector.Group o f h zero 0 (closing x))
        Copying               -> Just (Vector.Group Addition d zero zero 0 False)
        Capturing             -> Nothing
        First                 -> rotated (firsts a d)
        CapturingSecond       -> rotated (seconds a b)
        Second                -> rotated (seconds a b))
    <$> issue1 <*> data1 <*> first1 <*> second1 <*> hidden1 <*> pairA <*> pairB <*> weightWords <*> angleWords
  -- A register in front: the words come straight out of block RAMs, and the vector unit uses them as addresses of its tables.
  vectorOut = vectorUnit (register Nothing groups)

  -- Results of the vector unit, in the order of the groups: (lane, group) counted instead of divided.
  period = (\case { Gating -> wide; HeadNorm -> 1280; Rotating -> 1536; Attended -> 1024; _ -> narrow }) <$> stepNow
  blocksPer = (\case { Gating -> 72; Rotating -> 24; Attended -> 32; _ -> 20 }) <$> stepNow :: Signal dom (Unsigned 12)
  placeCounter :: Signal dom (Unsigned 12) -> Signal dom Bool -> Signal dom (Unsigned 2, Unsigned 12)
  placeCounter p event = c
   where c = register (0, 0) ((\b n e (l, q) -> if b then (0, 0) else if not e then (l, q) else if q + 1 == n then (l + 1, 0) else (l, q + 1))
                              <$> beginning <*> p <*> event <*> c)
  results = Vector.results <$> vectorOut
  resultPlace = placeCounter period (isJust <$> results)
  resultCount = counter (isJust <$> results) :: Signal dom (Unsigned 14)

  -- The norms of the heads go back to where the head came from.
  normWrite = (\s r (l, q) -> if s /= HeadNorm then Nothing else r >>= \(v, _) ->
      let p = q `shiftR` 6
          e = q .&. 63
      in Just (if p < 16 then (False, l, (p `shiftL` 7) + e, v) else (True, l, ((p - 16) `shiftL` 6) + e, v)))
    <$> stepNow <*> results <*> resultPlace
  residualWrite = (\s r (l, q) -> if s /= Residual then Nothing else (\(v, _) -> (l, truncateB q :: Unsigned 10, v)) <$> r)
                  <$> stepNow <*> results <*> resultPlace

  -- To INT8: blocks of 128 values, or for Q, K and V a block of 256 for each head, K and V with mantissas of 11 bits.
  converterInput = (\s r (_, q) n -> r >>= \(v, _) -> case s of
      Rotating -> Just (Converter.Group v (q >= 1024) (q .&. 63 == 63) (q .&. 63 == 63))
      _ | s == FirstNorm || s == SecondNorm || s == Gating || s == Attended -> Just (Converter.Group v False (q .&. 31 == 31) (q + 1 == n))
        | otherwise -> Nothing)
    <$> stepNow <*> results <*> resultPlace <*> period
  (small, scales, _) = converter converterInput
  smallPlace = placeCounter period (isJust <$> small)
  scalePlace = placeCounter blocksPer (isJust <$> scales)
  smallCount = counter (isJust <$> small) :: Signal dom (Unsigned 14)
  scaleCount = counter (isJust <$> scales) :: Signal dom (Unsigned 9)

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
  convertedVector = (\s pk -> pk >>= \(l, q, bytes) ->
      let p = q `shiftR` 6
          bitOf n = lsb (q `shiftR` n)
      in if s /= Rotating then Just (l, bitOf 4, truncateB (q `shiftR` 5) :: Unsigned 7, bytes)
         else if p < 16 then Just (truncateB p, bitOf 4, (((resize l `shiftL` 2) + truncateB (p `shiftR` 2)) `shiftL` 1) + (if bitOf 5 == 1 then 1 else 0), bytes)
         else Nothing)
    <$> stepNow <*> packed
  scaleLane = fst <$> scalePlace
  mantissaWrite = (\s sc (l, b) -> if s == Rotating then Nothing else (\x -> (l, truncateB b :: Unsigned 7, Converter.mantissa x)) <$> sc)
                  <$> stepNow <*> scales <*> scalePlace :: Signal dom (Maybe (Unsigned 2, Unsigned 7, Unsigned 16))
  powerWrite = (\s sc -> if s == Rotating then Nothing else sc >>= \x -> if Converter.final x then Just (Converter.power x) else Nothing) <$> stepNow <*> scales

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

  -- x after the layer, four groups to a beat.
  finalResults = (\s r -> if s == Final then r else Nothing) <$> stepNow <*> results
  hiddenBeats = register (repeat (repeat 0)) ((\r (_, q) old -> maybe old (\(v, _) -> replace (truncateB q :: Unsigned 2) v old) r) <$> finalResults <*> resultPlace <*> hiddenBeats)
  hiddenWrite = (\r (l, q) b ps -> r >>= \(v, _) -> if truncateB q /= (3 :: Unsigned 2) then Nothing else
      Just (Write (hidden (ps !! l) + resize (q `shiftR` 2)) maxBound (pack (reverse (concat (init b :< v))))))
    <$> finalResults <*> resultPlace <*> hiddenBeats <*> places

  -- ---------------------------------------------------------------------------------------------------------------------
  -- Writes wait in a queue. Registers first: the addresses are calculated in the cycle before.

  (writes, queued, noSecond, writesDone) = writeQueue (register Nothing ((<|>) <$> keyWrite <*> hiddenWrite)) (register Nothing scaleWrite) (writeAccepted memory)

  -- ---------------------------------------------------------------------------------------------------------------------
  -- When a step is finished

  lanes = (\Start{count} -> resize count) <$> setting :: Signal dom (Unsigned 14)
  finishedNow = (\s received spare rows sc vc rc ns wd vis n -> case s of
      Idle -> False
      Constants -> received && spare
      Reading -> received && spare
      FirstNorm -> sc == resize (20 * n) && vc == resize narrow * n
      SecondNorm -> sc == resize (20 * n) && vc == resize narrow * n
      HeadNorm -> rc == 1280 * n
      Rotating -> sc == resize (24 * n) && vc == 1536 * n && ns
      Waiting -> wd && vis
      Attending -> rows == 1024 * n
      Attended -> sc == resize (32 * n) && vc == 1024 * n
      Residual -> rc == resize narrow * n
      Gating -> sc == resize (72 * n) && vc == resize wide * n
      Product m -> rows == rowCount m
      Final -> rc == resize narrow * n && wd
      Settling -> wd && vis)
    <$> stepNow <*> allReceived <*> splitterFree <*> rowCounter <*> scaleCount <*> smallCount <*> resultCount <*> noSecond <*> writesDone
        <*> written memory <*> lanes
