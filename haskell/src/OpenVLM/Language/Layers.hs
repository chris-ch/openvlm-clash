-- | The layers of the language part: runs the order of work of doc/language-order.md on the blocks, with the memories between
-- them, for a pass of one to four positions. The software only starts a pass and says where things lie in DRAM.
--
-- > DRAM -> engine -> wide memory -> vector unit -> INT8 converter -> engine memories
-- >                                            \-> DRAM
--
-- So far every layer is only its MLP: x is read, normalised and goes through gate and up; SiLU(gate) times up goes through down,
-- and x plus the result goes back to DRAM. The attention of both kinds of layer follows.
module OpenVLM.Language.Layers
  ( Start(..), Step(..), Matrix(..), Progress(..), linearBeats, normalBeats, layers
  ) where

import Clash.Prelude
import Data.Maybe (fromMaybe, isJust)
import OpenVLM.Converter (converter)
import qualified OpenVLM.Converter as Converter
import OpenVLM.Encoder.VectorUnit (Function(..), Operation(..), Size(..), vectorUnit)
import qualified OpenVLM.Encoder.VectorUnit as Vector
import OpenVLM.Engine (Beat, Mode(..), Row(..), engine)
import qualified OpenVLM.Engine as Engine
import OpenVLM.Memory (Address, Memory(..), Reception(..), Requests(..), Write(..), reader, writeQueue)

-- | Where things lie. Weights: one block for each layer, of 'linearBeats' or 'normalBeats', in the order of the model: three linear
-- layers, then a normal one. x: 160 beats for each position.
data Start = Start
  { first      :: Unsigned 13   -- ^ the position of the first of the pass
  , count      :: Unsigned 3    -- ^ positions in the pass, 1 to 4
  , layerCount :: Unsigned 6    -- ^ at least 1
  , weightsAt  :: Address
  , hiddenAt   :: Address
  } deriving (Generic, NFDataX, Show, Eq)

-- | Weights of a linear layer and of a normal attention layer, in beats.
linearBeats, normalBeats :: Address
linearBeats = 966669
normalBeats = 917857

data Matrix = Gate | Up | Down
  deriving (Generic, NFDataX, Show, Eq)

-- | Where the work is, for the software and for tests.
data Progress = Progress
  { step  :: Step
  , layer :: Unsigned 6
  } deriving (Generic, NFDataX, Show, Eq)

data Step
  = Idle
  | Constants     -- ^ exponents of the matrices and the norm of the MLP
  | Reading       -- ^ x of the positions
  | Norm          -- ^ RMSNorm, to INT8
  | Product Matrix
  | Gating        -- ^ SiLU(gate) times up, to INT8
  | Final         -- ^ down + x, to DRAM
  | Settling      -- ^ until all writes are visible
  deriving (Generic, NFDataX, Show, Eq)

type Group = Vec 4 (Signed 32)

data Destination = ToHidden | ToWeights
  deriving (Generic, NFDataX, Show, Eq)

data Route = RouteNowhere | RouteExponents | RouteSplit Destination (Unsigned 10) | RouteEngine
  deriving (Generic, NFDataX, Show, Eq)

-- | What the vector unit is given, one cycle after its address.
data Issue = Issue
  { lane      :: Unsigned 2
  , operation :: Operation
  , word      :: Unsigned 12   -- ^ in the wide or hidden memory, or of the norm
  , closing   :: Bool
  } deriving (Generic, NFDataX, Show, Eq)

-- | Groups of four values in a vector of 2,560 and of 9,216.
narrow, wide :: Unsigned 12
narrow = 640
wide = 2304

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

  setting = register (Start 0 1 1 0 0) ((\s st old -> if st == Idle then fromMaybe old s else old) <$> start <*> stepNow <*> setting)

  state :: Signal dom (Step, Unsigned 6)
  state = register (Idle, 0) nextState
  nextState = transition <$> state <*> start <*> done <*> setting
  stepNow = fst <$> state
  layerNow = snd <$> state

  transition (s, l) starting finished Start{layerCount} = case s of
    Idle -> if isJust starting then (Constants, 0) else (s, l)
    _ | not finished -> (s, l)
    Constants      -> (Reading, l)
    Reading        -> (Norm, l)
    Norm           -> (Product Gate, l)
    Product Gate   -> (Product Up, l)
    Product Up     -> (Gating, l)
    Gating         -> (Product Down, l)
    Product Down   -> (Final, l)
    Final          -> (Settling, l)
    Settling       -> if l + 1 == layerCount then (Idle, 0) else (Constants, l + 1)

  -- The first cycle of every step; counters of a step start from 0 there. Whether a step is finished is known a cycle late.
  beginning = register False ((/=) <$> state <*> nextState)
  finishedLate = register False finishedNow
  beginningLate = register False beginning
  done = (\b bl f w m -> not b && not bl && f && not (isJust w) && not (isJust m))
         <$> beginning <*> beginningLate <*> finishedLate <*> vectorLanding <*> mantissaLanding
  counter :: KnownNat n => Signal dom Bool -> Signal dom (Unsigned n)
  counter event = n where n = register 0 ((\b e x -> if b then 0 else if e then x + 1 else x) <$> beginning <*> event <*> n)

  -- Every fourth layer is a normal attention layer.
  linear l = l .&. 3 /= 3
  -- Where the weights of the present layer begin: the sizes of the layers before, added up as the layers go.
  -- At the start, the setting that arrives, not the one in the register, which is still the one before.
  layerBase = register 0 ((\st new s fin (_, l) b -> case s of
      Idle -> weightsAt (fromMaybe st new)
      Settling | fin -> b + (if linear l then linearBeats else normalBeats)
      _ -> b) <$> setting <*> start <*> stepNow <*> done <*> state <*> layerBase)

  -- ---------------------------------------------------------------------------------------------------------------------
  -- Reading from DRAM: every step reads a list of pieces.

  piece :: Step -> Start -> Address -> Unsigned 6 -> Vec 4 Address -> Unsigned 7 -> Maybe (Address, Unsigned 18)
  piece s Start{count} base l ps k = case s of
    Constants | k == 0 -> Just (base, 1)
              | k == 1 -> Just (base + 161, 160)      -- the norm of the MLP, behind the one of attention
    Reading | k < resize count -> Just (ps !! (truncateB k :: Unsigned 2), 160)
    Product m | k == 0 -> Just (base + matrixAt m, rowLength m)
    _ -> Nothing
   where
    mlpAt = if linear l then 364045 else 315233
    matrixAt m = case m of { Gate -> mlpAt; Up -> mlpAt + 202752; Down -> mlpAt + 405504 }
  rowCount :: Matrix -> Unsigned 18
  rowCount m = case m of { Down -> 2560; _ -> 9216 }
  rowLength :: Matrix -> Unsigned 18
  rowLength m = case m of { Down -> 197120; _ -> 202752 }
  pieceNow k = piece <$> stepNow <*> setting <*> layerBase <*> layerNow <*> places <*> k
  -- Where x of each lane lies, calculated ahead in a register.
  places = register (repeat 0) ((\Start{first, hiddenAt} -> map (\l -> hiddenAt + 160 * (resize first + fromIntegral l)) (indicesI :: Vec 4 (Index 4)))
                                <$> setting)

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
              | otherwise -> RouteSplit ToWeights (resize i * 4)
    Reading -> RouteSplit ToHidden (resize i * 4)
    Product _ -> RouteEngine
    _ -> RouteNowhere
  lanePiece = truncateB <$> pieceNumber :: Signal dom (Unsigned 2)

  taken' = (\a r room' -> isJust a && case r of
      RouteSplit _ _ -> room'
      RouteNowhere -> False
      _ -> True) <$> arriving <*> route <*> splitterFree
  arrived = (\t a -> if t then a else Nothing) <$> taken' <*> arriving
  arrivedAt r = (\a x -> if x == r then a else Nothing) <$> arrived <*> route

  -- A beat of 32-bit values goes into a memory one group per cycle.
  splitter :: Signal dom (Maybe (Destination, Unsigned 2, Unsigned 10, Vec 4 Group, Index 4))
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
  weightWords = blockRam (replicate d640 (repeat 0)) readNarrow (fmap (\(_, w, g) -> (w, g)) <$> splitOf ToWeights)
  -- x of four positions.
  hiddenWords = map (\n -> blockRam (replicate d640 (repeat 0)) readNarrow
                       ((\s -> s >>= \(l, w, g) -> if l == fromIntegral n then Just (w, g) else Nothing) <$> splitOf ToHidden))
                    (indicesI :: Vec 4 (Index 4))

  -- Results of a matrix: one row gives a value for each of four positions; four rows make a word of each position. Gate and down
  -- go to the first half, up to the second, so that SiLU(gate) times up reads both at once.
  rowCounter = counter (isJust <$> rowResults) :: Signal dom (Unsigned 14)
  rowResults = (\s r -> case s of { Product _ -> r; _ -> Nothing }) <$> stepNow <*> (Engine.outputs <$> engineResults)
  rowBuffer = register (repeat (repeat 0)) ((\r n old -> maybe old (\v -> replace (truncateB n :: Unsigned 2) v old) r) <$> rowResults <*> rowCounter <*> rowBuffer)
                :: Signal dom (Vec 4 (Vec 4 (Signed 32)))
  wideWrite = (\r n b -> r >>= \v -> if truncateB n == (3 :: Unsigned 2) then Just (truncateB (n `shiftR` 2) :: Unsigned 12, transpose (init b :< v)) else Nothing)
              <$> rowResults <*> rowCounter <*> rowBuffer
  toSecond = (== Product Up) <$> stepNow
  half h = map (\n -> blockRam (replicate (SNat @2304) (repeat 0)) readWide
                 ((\s w -> w >>= \(a, ws) -> if s == h then Just (a, ws !! n) else Nothing) <$> toSecond <*> wideWrite))
               (indicesI :: Vec 4 (Index 4))
  firstWords = half False
  secondWords = half True

  -- INT8 inputs of the engine: for each position two halves of 64 values per block of 128, and a mantissa per block.
  vectorLanding = register Nothing convertedVector
  mantissaLanding = register Nothing mantissaWrite
  halves = map (\n -> map (\h -> blockRam (replicate d72 (repeat 0)) (truncateB <$> engineRequest :: Signal dom (Unsigned 7))
                   ((\w -> w >>= \(l, h', a, v) -> if l == fromIntegral n && h' == h then Just (a, v) else Nothing) <$> vectorLanding))
                   (0 :> 1 :> Nil)) (indicesI :: Vec 4 (Index 4))
  mantissaWords = map (\n -> pipe 0 (asyncRam d72 (truncateB <$> engineRequest :: Signal dom (Unsigned 7))
                     ((\w -> w >>= \(l, b, m) -> if l == fromIntegral n then Just (b, m) else Nothing) <$> mantissaLanding))) (indicesI :: Vec 4 (Index 4))
  vectorPowers = register (repeat 0) ((\p l old -> maybe old (\e -> replace l e old) p) <$> powerWrite <*> scaleLane <*> vectorPowers)
                   :: Signal dom (Vec 4 (Signed 6))

  -- ---------------------------------------------------------------------------------------------------------------------
  -- Engine

  matrixNow = (\case { Product m -> m; _ -> Gate }) <$> stepNow
  engineRow = register (Row Weights 2 20) ((\m -> if m == Down then Row Weights 5 72 else Row Weights 2 20) <$> matrixNow)
  exponentOf l m = (if linear l then 5 else 4) + case m of { Gate -> 0; Up -> 1; Down -> 2 } :: Index 8
  amounts = (\l m es ps -> map (\p -> fromIntegral (extend p - (es !! exponentOf l m) :: Signed 8)) ps)
            <$> layerNow <*> matrixNow <*> exponents <*> vectorPowers
  engineBeats = (\s a -> case s of { Product _ -> a; _ -> Nothing }) <$> stepNow <*> arrivedAt RouteEngine
  (engineRequest, engineResults) = engine engineRow engineBeats engineVectors (bundle mantissaWords) amounts
  engineVectors = unconcat d2 <$> bundle (map (\hs -> (++) <$> head hs <*> last hs) halves)

  -- ---------------------------------------------------------------------------------------------------------------------
  -- Vector unit: words from the memories, one group per cycle, lane after lane

  feeder :: Signal dom (Unsigned 3, Unsigned 2, Unsigned 12)
  feeder = register (0, 0, 0) (nextFeed <$> beginning <*> stepNow <*> setting <*> feeder <*> (Vector.ready <$> vectorOut) <*> room)
  issue = (\b s f ok -> if b then Nothing else feederIssue s f ok) <$> beginning <*> stepNow <*> feeder <*> room
  room = (< 24) <$> queued

  -- Lane, phase, number. A lane of 4 means the step has issued everything.
  nextFeed b s Start{count} (l, ph, i) r ok
    | b = (0, 0, 0)
    | l == 4 = (l, ph, i)
    | otherwise = case s of
        Norm -> case ph of
          0 -> if i == narrow - 1 then (l, 1, 0) else (l, 0, i + 1)
          1 -> if i < 5 then (l, 1, i + 1) else if r then (l, 2, 0) else (l, 1, i)
          _ -> if i == narrow - 1 then following else (l, 2, i + 1)
        Gating -> if i == wide - 1 then following else (l, 0, i + 1)
        Final | not ok -> (l, ph, i)
              | i == narrow - 1 -> following
              | otherwise -> (l, 0, i + 1)
        _ -> (l, ph, i)
   where following = if l + 1 == resize count then (4, 0, 0) else (l + 1, 0, 0)
  feederIssue s (l, ph, i) ok
    | l == 4 = Nothing
    | otherwise = case s of
        Norm -> case ph of
          0 -> Just (Issue lane' (Measurement Elements2048) i (i == narrow - 1))
          1 -> Nothing
          _ -> Just (Issue lane' Normalisation i (i == narrow - 1))
        Gating -> Just (Issue lane' (Gated Silu) i (i == wide - 1))
        Final | ok -> Just (Issue lane' Addition i (i == narrow - 1))
        _ -> Nothing
   where lane' = truncateB l

  issue1 = pipe Nothing issue
  readWide = maybe 0 word <$> issue
  readNarrow = (\x -> truncateB x :: Unsigned 10) <$> readWide
  pick ws = (\is vs -> maybe (repeat 0) (\x -> vs !! lane x) is) <$> issue1 <*> bundle ws
  first1 = pick firstWords
  second1 = pick secondWords
  hidden1 = pick hiddenWords
  groups = (\is f s h wt -> is >>= \x -> case operation x of
      Measurement n -> Just (Vector.Group (Measurement n) h (repeat 0) (repeat 0) 0 (closing x))
      Normalisation -> Just (Vector.Group Normalisation h wt (repeat 0) 0 (closing x))
      Gated g       -> Just (Vector.Group (Gated g) f s (repeat 0) 0 (closing x))
      o             -> Just (Vector.Group o f h (repeat 0) 0 (closing x)))
    <$> issue1 <*> first1 <*> second1 <*> hidden1 <*> weightWords
  -- A register in front: the words come straight out of block RAMs, and the vector unit uses them as addresses of its tables.
  vectorOut = vectorUnit (register Nothing groups)

  -- Results of the vector unit, in the order of the groups: (lane, group) counted instead of divided.
  period = (\s -> if s == Gating then wide else narrow) <$> stepNow
  blocksPer = (\s -> if s == Gating then 72 else 20) <$> stepNow :: Signal dom (Unsigned 12)
  placeCounter :: Signal dom (Unsigned 12) -> Signal dom Bool -> Signal dom (Unsigned 2, Unsigned 12)
  placeCounter p event = c
   where c = register (0, 0) ((\b n e (l, q) -> if b then (0, 0) else if not e then (l, q) else if q + 1 == n then (l + 1, 0) else (l, q + 1))
                              <$> beginning <*> p <*> event <*> c)
  results = Vector.results <$> vectorOut
  resultPlace = placeCounter period (isJust <$> results)
  resultCount = counter (isJust <$> results) :: Signal dom (Unsigned 14)

  -- To INT8, in blocks of 128 values.
  converterInput = (\s r (_, q) n -> r >>= \(v, _) ->
      if s == Norm || s == Gating then Just (Converter.Group v False (q .&. 31 == 31) (q + 1 == n)) else Nothing)
    <$> stepNow <*> results <*> resultPlace <*> period
  (small, scales, _) = converter converterInput
  smallPlace = placeCounter period (isJust <$> small)
  scalePlace = placeCounter blocksPer (isJust <$> scales)
  smallCount = counter (isJust <$> small) :: Signal dom (Unsigned 14)
  scaleCount = counter (isJust <$> scales) :: Signal dom (Unsigned 9)

  -- INT8 values for the engine: 16 groups make a half block.
  packer = register (repeat (repeat 0)) ((\v (_, q) old -> maybe old (\x -> replace (truncateB q :: Unsigned 4) x old) v) <$> small <*> smallPlace <*> packer)
             :: Signal dom (Vec 16 (Vec 4 (Signed 8)))
  convertedVector = (\v (l, q) p -> v >>= \x -> if truncateB q /= (15 :: Unsigned 4) then Nothing
      else Just (l, lsb (q `shiftR` 4), truncateB (q `shiftR` 5) :: Unsigned 7, concat (init p :< x)))
    <$> small <*> smallPlace <*> packer
  scaleLane = fst <$> scalePlace
  mantissaWrite = (\s (l, b) -> (\x -> (l, truncateB b :: Unsigned 7, Converter.mantissa x)) <$> s) <$> scales <*> scalePlace
                  :: Signal dom (Maybe (Unsigned 2, Unsigned 7, Unsigned 16))
  powerWrite = (\s -> s >>= \x -> if Converter.final x then Just (Converter.power x) else Nothing) <$> scales

  -- x after the layer, four groups to a beat.
  finalResults = (\s r -> if s == Final then r else Nothing) <$> stepNow <*> results
  hiddenBeats = register (repeat (repeat 0)) ((\r (_, q) old -> maybe old (\(v, _) -> replace (truncateB q :: Unsigned 2) v old) r) <$> finalResults <*> resultPlace <*> hiddenBeats)
  hiddenWrite = (\r (l, q) b ps -> r >>= \(v, _) -> if truncateB q /= (3 :: Unsigned 2) then Nothing else
      Just (Write (ps !! l + resize (q `shiftR` 2)) maxBound (pack (reverse (concat (init b :< v))))))
    <$> finalResults <*> resultPlace <*> hiddenBeats <*> places

  -- ---------------------------------------------------------------------------------------------------------------------
  -- Writes wait in a queue. A register first: the addresses are calculated in the cycle before.

  (writes, queued, _, writesDone) = writeQueue (register Nothing hiddenWrite) (pure Nothing) (writeAccepted memory)

  -- ---------------------------------------------------------------------------------------------------------------------
  -- When a step is finished

  lanes = (\Start{count} -> resize count) <$> setting :: Signal dom (Unsigned 14)
  finishedNow = (\s received spare rows sc vc rc wd vis n -> case s of
      Idle -> False
      Constants -> received && spare
      Reading -> received && spare
      Norm -> sc == resize (20 * n) && vc == resize narrow * n
      Gating -> sc == resize (72 * n) && vc == resize wide * n
      Product m -> resize rows == rowCount m
      Final -> rc == resize narrow * n && wd
      Settling -> wd && vis)
    <$> stepNow <*> allReceived <*> splitterFree <*> rowCounter <*> scaleCount <*> smallCount <*> resultCount <*> writesDone
        <*> written memory <*> lanes
