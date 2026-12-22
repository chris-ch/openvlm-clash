-- | The layers of the image encoder: runs the order of work of doc/encoder-order.md on the blocks of the encoder, with the
-- memories between them. The software only starts it and says where things lie in DRAM.
--
-- > DRAM -> engine -> wide memory -> vector unit -> INT8 converter -> engine memories
-- >    \-> attention unit -/       \-> hidden memory, DRAM            \-> Q, K, V to DRAM
--
-- At the start, the colours of four patches go through the patch matrix, and the learned positions are added. A layer has two halves:
-- first every group of four patches makes its Q, K and V; then every group goes through attention and the feed-forward network. At the
-- end, the four patches of a group make one image vector of the merger, and four image vectors go through its matrices at once. Values of
-- all patches stay in DRAM; on the chip are only those of four patches.
module OpenVLM.Encoder.Layers
  ( Address, Burst(..), Write(..), Start(..), Memory(..), Requests(..), Step(..), Matrix(..), Progress(..), layerBeats, endBeats, layers, encoderTop, encoderSimulationTop
  ) where

import Clash.Annotations.SynthesisAttributes (Attr(StringAttr), annotate)
import Clash.Prelude
import Data.Maybe (fromMaybe, isJust)
import OpenVLM.Attention.Scores (HeadSize(..), KeyScale(KeyScale), QueryScale)
import OpenVLM.Attention.Unit (HeadBeat(..), attention)
import qualified OpenVLM.Attention.Unit as Attention
import OpenVLM.Converter (converter)
import qualified OpenVLM.Converter as Converter
import OpenVLM.Encoder.VectorUnit (Function(..), Operation(..), Size(..), vectorUnit)
import qualified OpenVLM.Encoder.VectorUnit as Vector
import OpenVLM.Engine (Beat, Mode(..), Row(..), engine)
import qualified OpenVLM.Engine as Engine

-- | In beats of 64 bytes.
type Address = Unsigned 26

-- | Up to 64 beats.
data Burst = Burst
  { from  :: Address
  , count :: Unsigned 7
  } deriving (Generic, NFDataX, Show, Eq)

data Write = Write
  { place :: Address
  , bytes :: BitVector 64   -- ^ which bytes to write, lowest bit first
  , beat  :: Beat
  } deriving (Generic, NFDataX, Show, Eq)

-- | Where things lie. Weights: one block of 'layerBeats' for each layer, and one of 'endBeats' for the start and the end. Colours:
-- 12 beats for each patch, the 768 values from 0 to 255. Learned positions: 64 beats for each patch. Hidden state: 64 beats for each
-- patch and one with its mean. Angles: 4 beats for each patch. Q: 16 beats for each patch and one with its scales. K and V: head after
-- head, one beat for each patch. Scales of K and V: head after head, 32 in a beat. Image vectors: 160 beats each.
data Start = Start
  { patches     :: Unsigned 11   -- ^ a multiple of 4, at most 1,024
  , layerCount  :: Unsigned 5    -- ^ may be 0
  , weightsAt   :: Address
  , endsAt      :: Address
  , coloursAt   :: Address
  , positionsAt :: Address
  , hiddenAt    :: Address
  , anglesAt    :: Address
  , queriesAt   :: Address
  , keysAt      :: Address
  , valuesAt    :: Address
  , keyScalesAt :: Address
  , valueScalesAt :: Address
  , vectorsAt   :: Address
  } deriving (Generic, NFDataX, Show, Eq)

-- | What the memory tells the encoder.
data Memory dom = Memory
  { burstAccepted :: Signal dom Bool
  , incoming      :: Signal dom (Maybe Beat)  -- ^ stays until it is taken
  , writeAccepted :: Signal dom Bool
  , written       :: Signal dom Bool          -- ^ all accepted writes are visible to reads
  }

data Requests dom = Requests
  { burst        :: Signal dom (Maybe Burst)  -- ^ stays until it is accepted
  , taken        :: Signal dom Bool           -- ^ the incoming beat is used in this cycle
  , writeRequest :: Signal dom (Maybe Write)  -- ^ stays until it is accepted
  }

-- | Weights of a layer: one beat with the exponents of the four matrices, weights and biases of the two norms, the matrices.
layerBeats :: Address
layerBeats = 1 + 4 * 64 + 3072 * 9 + 1024 * 9 + 4096 * 9 + 1024 * 35

-- | Weights of the start and the end: one beat with the exponents of the three matrices, weights and biases of the norm of the merger,
-- the patch matrix and the two matrices of the merger.
endBeats :: Address
endBeats = 1 + 2 * 64 + 1024 * 13 + 4096 * 35 + 2560 * 35

-- | The scale of a colour value: it stands for (c - 128) * 32897 / 2^6, in units of 2^-16, about (c - 128) / 127.5.
pixelMantissa :: Unsigned 16
pixelMantissa = 32897
pixelPower :: Signed 6
pixelPower = 6

data Matrix = Qkv | Output | Up | Down | Patch | MergerUp | MergerDown
  deriving (Generic, NFDataX, Show, Eq)

-- | Where the work is, for the software and for tests.
data Progress = Progress
  { step  :: Step
  , layer :: Unsigned 5   -- ^ the number of layers during the merger
  , group :: Unsigned 9   -- ^ of four patches
  } deriving (Generic, NFDataX, Show, Eq)

data Step
  = Idle
  | StemConstants      -- ^ exponents and the norm of the start and the end
  | StemRead           -- ^ learned positions and colours, twice, of four patches
  | Embedded           -- ^ patch matrix + positions, to DRAM
  | FirstConstants     -- ^ exponents and the first norm of a layer
  | FirstRead          -- ^ x, mean and angles of four patches
  | FirstNorm
  | Product Matrix
  | Rotating           -- ^ Q and K rotated, and V; all to INT8 and to DRAM
  | Settling              -- ^ until all writes are visible; the group says what follows
  | SecondConstants
  | SecondRead         -- ^ x, mean and Q of four patches
  | Attending
  | Attended           -- ^ the results of attention to INT8
  | Residual           -- ^ output + x, to the hidden memory
  | SecondNorm
  | Activation         -- ^ GELU, to INT8
  | Final              -- ^ fc2 + x, to DRAM
  | MergerConstants
  | MergerRead         -- ^ x and mean of four patches
  | MergerNorm         -- ^ to INT8, one vector of 4,096 for the engine
  | Emission               -- ^ image vectors to DRAM
  deriving (Generic, NFDataX, Show, Eq)

-- | What the vector unit does with the words it is given, one cycle after their address.
data Tag
  = Plain Operation
  | Capturing            -- ^ keep the first word of a pair for the rotation
  | First              -- ^ rotate the first halves of a pair, keep the second word
  | CapturingSecond      -- ^ rotate the second halves, and keep the first word of the next pair
  | Second             -- ^ rotate the second halves, without reading
  | Emitting           -- ^ not to the vector unit: a word of an image vector, to DRAM
  deriving (Generic, NFDataX, Show, Eq)

data Issue = Issue
  { lane  :: Unsigned 2
  , tag   :: Tag
  , word  :: Unsigned 10      -- ^ in the wide or hidden memory, or of the norm
  , angle :: Unsigned 4       -- ^ group of the angles, for the rotation
  , closing :: Bool
  } deriving (Generic, NFDataX, Show, Eq)

type Group = Vec 4 (Signed 32)

data Destination = ToHidden | ToAngles | ToWeights | ToBiases
  deriving (Generic, NFDataX, Show, Eq)

layers
  :: forall dom. HiddenClockResetEnable dom
  => Signal dom (Maybe Start)   -- ^ ignored while busy
  -> Memory dom
  -> (Signal dom Progress, Requests dom)
layers start memory = ((\(s, l, g) -> Progress s l g) <$> state, Requests bursts taken' writes)
 where
  pipe :: NFDataX a => a -> Signal dom a -> Signal dom a
  pipe = delay

  -- ---------------------------------------------------------------------------------------------------------------------
  -- Sequencer: the steps, one after the other

  setting = register (Start 4 1 0 0 0 0 0 0 0 0 0 0 0 0) ((\s st old -> if st == Idle then fromMaybe old s else old) <$> start <*> stepNow <*> setting)

  state :: Signal dom (Step, Unsigned 5, Unsigned 9)
  state = register (Idle, 0, 0) nextState
  nextState = transition <$> state <*> start <*> done <*> setting
  stepNow = (\(s, _, _) -> s) <$> state
  layerNow = (\(_, l, _) -> l) <$> state
  groupNow = (\(_, _, g) -> g) <$> state

  transition (s, l, g) starting finished Start{patches, layerCount} = case s of
    Idle -> if isJust starting then (StemConstants, 0, 0) else (s, l, g)
    _ | not finished -> (s, l, g)
    StemConstants   -> (StemRead, l, g)
    StemRead        -> (Product Patch, l, g)
    Product Patch   -> (Embedded, l, g)
    Embedded        -> if lastGroup then (Settling, l, 2) else (StemRead, l, g + 1)
    FirstConstants  -> (FirstRead, l, g)
    FirstRead       -> (FirstNorm, l, g)
    FirstNorm       -> (Product Qkv, l, g)
    Product Qkv     -> (Rotating, l, g)
    Rotating        -> if lastGroup then (Settling, l, 0) else (FirstRead, l, g + 1)
    Settling           -> case g of
      0 -> (SecondConstants, l, 0)
      1 | l + 1 /= layerCount -> (FirstConstants, l + 1, 0)
      2 | layerCount /= 0 -> (FirstConstants, 0, 0)
      3 -> (Idle, 0, 0)
      _ -> (MergerConstants, layerCount, 0)
    SecondConstants -> (SecondRead, l, g)
    SecondRead      -> (Attending, l, g)
    Attending       -> (Attended, l, g)
    Attended        -> (Product Output, l, g)
    Product Output  -> (Residual, l, g)
    Residual        -> (SecondNorm, l, g)
    SecondNorm      -> (Product Up, l, g)
    Product Up      -> (Activation, l, g)
    Activation      -> (Product (if l == layerCount then MergerDown else Down), l, g)
    Product Down    -> (Final, l, g)
    Final           -> if lastGroup then (Settling, l, 1) else (SecondRead, l, g + 1)
    MergerConstants -> (MergerRead, l, g)
    MergerRead      -> (MergerNorm, l, g)
    MergerNorm      -> if g .&. 3 == 3 || lastGroup then (Product MergerUp, l, g) else (MergerRead, l, g + 1)
    Product MergerUp -> (Activation, l, g)
    Product MergerDown -> (Emission, l, g)
    Emission            -> if lastGroup then (Settling, l, 3) else (MergerRead, l, g + 1)
   where lastGroup = extend g * 4 + 4 == patches

  -- The first cycle of every step. Counters of a step start from 0 there.
  beginning = register False ((\old new -> old /= new) <$> state <*> nextState)
  -- Writes into the engine's memories wait a cycle in a register; a step is done only once they have landed. Whether a step is finished
  -- is known a cycle late, from a register; in the first two cycles of a step it still speaks of the step before, or of counters that
  -- are not yet back at 0, and does not count.
  finishedLate = register False finishedNow
  beginningLate = register False beginning
  done = (\b bl f w m -> not b && not bl && f && not (isJust w) && not (isJust m))
         <$> beginning <*> beginningLate <*> finishedLate <*> vectorLanding <*> mantissaLanding
  -- A counter of events within a step.
  counter :: KnownNat n => Signal dom Bool -> Signal dom (Unsigned n)
  counter event = n where n = register 0 ((\b e x -> if b then 0 else if e then x + 1 else x) <$> beginning <*> event <*> n)

  patchOf :: Unsigned 9 -> Unsigned 2 -> Unsigned 11
  patchOf g p = extend g * 4 + extend p
  scaleBeats Start{patches} = resize ((patches + 31) `shiftR` 5) :: Address

  -- ---------------------------------------------------------------------------------------------------------------------
  -- Reading from DRAM: every step reads a list of pieces.

  -- Addresses come from registers (the layer's weights, the places of the patches, the strides of the heads): no multiplication
  -- on the way to a burst. Lengths are constants.
  piece :: Step -> Start -> Address -> Vec 4 Place -> Vec 16 (Address, Address) -> Unsigned 7 -> Maybe (Address, Unsigned 18)
  piece s st@Start{..} layerAt ps ss k = case s of
    StemConstants   | k == 0 -> Just (endsAt, 129)
    MergerConstants | k == 0 -> Just (endsAt, 129)
    StemRead        | k < 4  -> Just (position (ps !! lowLane), 64)
                    | k < 12 -> Just (colour (ps !! (truncateB ((k - 4) `shiftR` 1) :: Unsigned 2)), 12)
    MergerRead      | k < 4  -> Just (hidden (ps !! lowLane), 65)
    FirstConstants  | k == 0 -> Just (layerAt, 129)
    SecondConstants | k == 0 -> Just (layerAt + 129, 128)
    FirstRead       | k < 8  -> Just (if even k then (hidden pairLane, 65) else (angles pairLane, 4))
    SecondRead      | k < 8  -> Just (if even k then (hidden pairLane, 65) else (query pairLane, 17))
    Product m       | k == 0 -> Just (matrixAt m, rowLength m)
    Attending       | k < 64 -> Just (case k .&. 3 of
                                   0 -> (keyScalesAt + snd stride, resize blocks)
                                   1 -> (valueScalesAt + snd stride, resize blocks)
                                   2 -> (keysAt + fst stride, resize patches)
                                   _ -> (valuesAt + fst stride, resize patches))
    _ -> Nothing
   where
    lowLane = truncateB k :: Unsigned 2
    pairLane = ps !! (truncateB (k `shiftR` 1) :: Unsigned 2)
    stride = ss !! (truncateB (k `shiftR` 2) :: Unsigned 4)
    blocks = scaleBeats st
    matrixAt m = case m of
      Qkv -> layerAt + 257
      Output -> layerAt + 27905
      Up -> layerAt + 37121
      Down -> layerAt + 73985
      Patch -> endsAt + 129
      MergerUp -> endsAt + 13441
      MergerDown -> endsAt + 156801
  rowCount :: Matrix -> Unsigned 18
  rowCount m = case m of { Qkv -> 3072; Output -> 1024; Up -> 4096; Down -> 1024; Patch -> 1024; MergerUp -> 4096; MergerDown -> 2560 }
  -- Rows times beats per row.
  rowLength :: Matrix -> Unsigned 18
  rowLength m = case m of { Qkv -> 27648; Output -> 9216; Up -> 36864; Down -> 35840; Patch -> 13312; MergerUp -> 143360; MergerDown -> 89600 }
  pieceNow k = piece <$> stepNow <*> setting <*> layerBase <*> places <*> strides <*> k
  layerBase = register 0 ((\st l -> weightsAt st + resize l * layerBeats) <$> setting <*> layerNow)

  -- Bursts of at most 64 beats.
  reader :: Signal dom (Unsigned 7, Address, Unsigned 18)
  reader = register (0, 0, 0) (nextRead <$> beginning <*> beginningLate <*> reader <*> burstAccepted memory <*> upcoming <*> pieceNow (pure 0))
  -- The piece after the present one, found a cycle ahead in a register: the pieces after k + 1 and after k + 2 side by side.
  upcoming = register Nothing ((\b l (_, _, left) a one two -> if not b && not l && left /= 0 && a && left <= 64 then two else one)
                               <$> beginning <*> beginningLate <*> reader <*> burstAccepted memory
                               <*> pieceNow ((\(k, _, _) -> k + 1) <$> reader) <*> pieceNow ((\(k, _, _) -> k + 2) <$> reader))
  nextRead b l (k, address, left) accepted following firstPiece
    | b = (0, 0, 0)
    | l = maybe (0, 0, 0) (\(a, n) -> (0, a, n)) firstPiece   -- the registers of the addresses are ready a cycle after the step begins
    | left == 0 = (k, address, left)   -- everything asked for: the piece counter must not wrap around and read again
    | accepted && left <= 64 = maybe (k + 1, 0, 0) (\(a, n) -> (k + 1, a, n)) following
    | accepted = (k, address + 64, left - 64)
    | otherwise = (k, address, left)
  bursts = (\b (_, address, left) -> if b || left == 0 then Nothing else Just (Burst address (resize (min 64 left))))
           <$> beginning <*> reader

  -- The beats in the order of the pieces.
  receiver :: Signal dom (Unsigned 7, Unsigned 18, Unsigned 18)
  -- Piece, beat, and the length of the piece (0 once all pieces are in), kept so that the end of a piece is one comparison.
  receiver = register (0, 0, 0) receiverNext
  receiverNext = (\b t (k, i, n) first following -> if b then (0, 0, lengthOf first) else if not t then (k, i, n) else
                     if i + 1 == n then (k + 1, 0, lengthOf following) else (k, i + 1, n))
                 <$> beginning <*> taken' <*> receiver <*> pieceNow (pure 0) <*> pieceNow ((\(k, _, _) -> k + 1) <$> receiver)
  lengthOf = maybe 0 snd
  pieceNumber = (\(k, _, _) -> k) <$> receiver
  beatNumber = (\(_, i, _) -> i) <$> receiver
  allReceived = (\b (_, _, n) -> not b && n == 0) <$> beginning <*> receiver

  elementsOf :: Beat -> Vec 16 (Signed 32)
  elementsOf b = reverse (bitCoerce b)
  groupsOf :: Beat -> Vec 4 Group
  groupsOf = unconcat d4 . elementsOf
  bytesOf :: Beat -> Vec 64 (Signed 8)
  bytesOf b = reverse (bitCoerce b)

  -- Where the incoming beat goes.
  arriving = incoming memory
  -- Decided a cycle ahead, in a register: the routes of the four possible next beats are found side by side, and a multiplexer
  -- picks one. From the present step: no beat arrives in the first cycle of a step, as the step before has received all of its own.
  route = register RouteNowhere ((\s b t (k, i, n) -> if b then routeOf s 0 0 else if not t then routeOf s k i
                                                    else if i + 1 == n then routeOf s (k + 1) 0 else routeOf s k (i + 1))
                                 <$> stepNow <*> beginning <*> taken' <*> receiver)
  routeOf :: Step -> Unsigned 7 -> Unsigned 18 -> Route
  routeOf s k i = case s of
      _ | s == FirstConstants || s == StemConstants || s == MergerConstants ->
          if i == 0 then RouteExponents else if i <= 64 then RouteSplit ToWeights (resize (i - 1) * 4) else RouteSplit ToBiases (resize (i - 65) * 4)
      StemRead | k < 4 -> RouteSplit ToHidden (resize i * 4)
               | otherwise -> RouteColours
      MergerRead | i < 64 -> RouteSplit ToHidden (resize i * 4)
                 | otherwise -> RouteMean
      SecondConstants | i < 64 -> RouteSplit ToWeights (resize i * 4)
                      | otherwise -> RouteSplit ToBiases (resize (i - 64) * 4)
      FirstRead | even k && i < 64 -> RouteSplit ToHidden (resize i * 4)
                | even k -> RouteMean
                | otherwise -> RouteSplit ToAngles (resize i * 4)
      SecondRead | even k && i < 64 -> RouteSplit ToHidden (resize i * 4)
                 | even k -> RouteMean
                 | i < 16 -> RouteQuery
                 | otherwise -> RouteQueryScales
      Product _ -> RouteEngine
      Attending -> case k .&. 3 of { 0 -> RouteKeyScales; 1 -> RouteValueScales; _ -> RouteHead }
      _ -> RouteNowhere
  lanePiece = (\s k -> case s of
      StemRead | k < 4 -> truncateB k
               | otherwise -> truncateB ((k - 4) `shiftR` 1)
      MergerRead -> truncateB k
      _ -> truncateB (k `shiftR` 1)) <$> stepNow <*> pieceNumber :: Signal dom (Unsigned 2)
  -- Colours come twice: the second time for the inputs from 768 on, block 6 and up.
  colourBlock = (\k i -> truncateB (i `shiftR` 1) + (if lsb k == 1 then 6 else 0)) <$> pieceNumber <*> beatNumber :: Signal dom (Unsigned 5)

  taken' = (\a r room' ready' -> isJust a && case r of
      RouteSplit _ _ -> room'
      RouteHead -> ready'
      RouteNowhere -> False
      _ -> True) <$> arriving <*> route <*> splitterFree <*> (Attention.ready <$> attended)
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

  exponents = register (repeat 0) ((\a old -> maybe old (\b -> reverse (bitCoerce (truncateB b :: BitVector 32))) a) <$> arrivedAt RouteExponents <*> exponents)
                :: Signal dom (Vec 4 (Signed 8))
  means = register (repeat 0) ((\a l m (ml, mv) old -> case (a, m) of
      (Just b, _) -> replace l (head (elementsOf b)) old
      (_, True) -> replace ml mv old
      _ -> old) <$> arrivedAt RouteMean <*> lanePiece <*> residualMean <*> meanPlace <*> means) :: Signal dom (Vec 4 (Signed 32))
  queryScales = register (repeat (repeat (0, 0))) ((\a l old -> maybe old (\b -> replace l (map entry (reverse (bitCoerce b :: Vec 16 (BitVector 32)))) old) a)
                                                  <$> arrivedAt RouteQueryScales <*> lanePiece <*> queryScales) :: Signal dom (Vec 4 (Vec 16 QueryScale))
  entry e = (unpack (slice d15 d0 e), unpack (slice d21 d16 e))

  constant d = blockRam (replicate d256 (repeat 0)) readWord
                        (fmap (\(_, w, g) -> (truncateB w :: Unsigned 8, g)) <$> splitOf d)
  weightWords = constant ToWeights
  biasWords = constant ToBiases
  -- cos and sin of four patches, 16 words each; read one cycle ahead, as the wide memory.
  angleWords = blockRam (replicate d64 (repeat 0)) ((\is -> maybe 0 (\x -> resize (lane x) * 16 + resize (angle x)) is :: Unsigned 6) <$> issue)
                        (fmap (\(l, w, g) -> (resize l * 16 + resize (truncateB w :: Unsigned 4) :: Unsigned 6, g)) <$> splitOf ToAngles) :: Signal dom Group

  -- x of four patches. Written from DRAM or by the residual addition.
  hiddenWords = map hiddenBank indicesI
  hiddenBank :: Index 4 -> Signal dom Group
  hiddenBank n = blockRam (replicate d256 (repeat 0)) readWord (mux (isJust <$> splitOf ToHidden)
                   ((\s -> s >>= \(l, w, g) -> if l == fromIntegral n then Just (truncateB w, g) else Nothing) <$> splitOf ToHidden)
                   ((\r -> r >>= \(l, w, g) -> if l == fromIntegral n then Just (w, g) else Nothing) <$> residualWrite))

  -- Results of a matrix or of attention: one row gives a value for each of four patches; four rows make a word of each patch.
  rowCounter = counter (isJust <$> rowResults) :: Signal dom (Unsigned 13)
  rowResults = (\s r a -> case s of { Attending -> snd <$> a; Product _ -> r; _ -> Nothing }) <$> stepNow <*> (Engine.outputs <$> engineResults) <*> (Attention.results <$> attended)
  rowBuffer = register (repeat (repeat 0)) ((\r n old -> maybe old (\v -> replace (truncateB n :: Unsigned 2) v old) r) <$> rowResults <*> rowCounter <*> rowBuffer)
                :: Signal dom (Vec 4 (Vec 4 (Signed 32)))
  wideWrite = (\r n b -> r >>= \v -> if truncateB n == (3 :: Unsigned 2) then Just (truncateB (n `shiftR` 2) :: Unsigned 10, transpose (init b :< v)) else Nothing)
              <$> rowResults <*> rowCounter <*> rowBuffer
  wideWords = map (\n -> blockRam (replicate d1024 (repeat 0)) readWide (fmap (\(w, ws) -> (w, ws !! n)) <$> wideWrite)) (indicesI :: Vec 4 (Index 4))

  -- INT8 inputs of the engine: for each patch two halves of 64 values per block of 128, and a mantissa per block.
  vectorWrite :: Signal dom (Maybe (Unsigned 2, Bit, Unsigned 5, Vec 64 (Signed 8)))
  vectorWrite = (\a o i l cb c -> case (a, o) of
      (Just b, _) -> Just (l, lsb i, truncateB (i `shiftR` 1), bytesOf b)
      (_, Just b) -> Just (l, lsb i, cb, map (`complementBit` 7) (bytesOf b))   -- c - 128
      _ -> c) <$> arrivedAt RouteQuery <*> arrivedAt RouteColours <*> beatNumber <*> lanePiece <*> colourBlock <*> convertedVector
  halves = map (\n -> map (\h -> blockRam (replicate d32 (repeat 0)) engineAddress
                   ((\w -> w >>= \(l, h', a, v) -> if l == fromIntegral n && h' == h then Just (a, v) else Nothing) <$> vectorLanding))
                   (0 :> 1 :> Nil)) (indicesI :: Vec 4 (Index 4))
  mantissaWords = map (\n -> pipe 0 (asyncRam d32 (truncateB <$> engineRequest)
                     ((\w -> w >>= \(l, b, m) -> if l == fromIntegral n then Just (b, m) else Nothing) <$> mantissaLanding))) (indicesI :: Vec 4 (Index 4))
  vectorLanding = register Nothing vectorWrite
  mantissaLanding = register Nothing mantissaWrite
  vectorPowers = register (repeat 0) ((\p l o ol old -> case o of
      Just _ -> replace ol pixelPower old
      Nothing -> maybe old (\(_, e) -> replace l e old) p) <$> powerWrite <*> powerLane <*> arrivedAt RouteColours <*> lanePiece <*> vectorPowers)
                   :: Signal dom (Vec 4 (Signed 6))

  -- ---------------------------------------------------------------------------------------------------------------------
  -- Engine and attention

  matrixNow = (\case { Product m -> m; _ -> Qkv }) <$> stepNow
  -- In a register: the row decides the inputs of many multipliers. It changes only when a step begins, and no beat comes then.
  engineRow = register (Row Weights 1 8) $ (\s m -> case s of
      Attending -> Row KeyQuery 0 1
      _ | m == Patch -> Row Weights 1 12
        | m == Down || m == MergerUp || m == MergerDown -> Row Weights 3 32
        | otherwise -> Row Weights 1 8) <$> stepNow <*> matrixNow
  exponentOf m = case m of { Qkv -> 0; Output -> 1; Up -> 2; Down -> 3; Patch -> 0; MergerUp -> 1; MergerDown -> 2 } :: Index 4
  amounts = (\m es ps -> map (\p -> fromIntegral (extend p - (es !! exponentOf m) :: Signed 8)) ps)
            <$> matrixNow <*> exponents <*> vectorPowers
  engineBeats = (\s a k -> case s of { Attending -> k; Product _ -> a; _ -> Nothing }) <$> stepNow <*> arrivedAt RouteEngine <*> (Attention.keys <$> attended)
  (engineRequest, engineResults) = engine engineRow engineBeats engineVectors (bundle mantissaWords) amounts
  -- Q times K reads the block of the head that enters, and uses one half of it.
  engineAddress = (\s r h -> if s == Attending then resize (h `shiftR` 1) else truncateB r :: Unsigned 5) <$> stepNow <*> engineRequest <*> headIn
  wholeVectors = map (\hs -> (++) <$> head hs <*> last hs) halves
  half1 = pipe 0 (lsb <$> headIn)
  -- One bit in a register, decided a cycle ahead, and copied by Vivado: it chooses between 5,120 bits.
  attendingLate = annotate (StringAttr "max_fanout" "64" :> Nil) (register False ((== Attending) <$> stepNow))
  engineVectors = (\attending h vs -> if not attending then unconcat d2 vs else
                     let part v = if h == 0 then takeI v else dropI v :: Vec 64 (Signed 8)
                         pair a b = part (vs !! (a :: Index 4)) ++ part (vs !! (b :: Index 4))
                     in (pair 0 1 :> repeat 0 :> Nil) :> (pair 2 3 :> repeat 0 :> Nil) :> Nil)
                  <$> attendingLate <*> half1 <*> bundle wholeVectors

  -- K and V of the current head, with their scales from a small memory.
  scaleMemory r = asyncRam d32 (truncateB . (`shiftR` 5) <$> beatNumber) ((\a i -> (\b -> (truncateB i :: Unsigned 5, b)) <$> a) <$> arrivedAt r <*> beatNumber)
  keyScaleWords = scaleMemory RouteKeyScales
  valueScaleWords = scaleMemory RouteValueScales
  headIn = counter ((\t r k i n -> t && r == RouteHead && k .&. 3 == 3 && i + 1 == n) <$> taken' <*> route <*> pieceNumber <*> beatNumber
                                                                          <*> (resize . patches <$> setting)) :: Signal dom (Unsigned 4)
  headBeat = (\a r k i ks vs Start{patches} -> case (a, r) of
      (Just b, RouteHead) ->
        let e = (if k .&. 3 == 2 then ks else vs) :: Beat
            s = (reverse (bitCoerce e) :: Vec 32 (BitVector 16)) !! (truncateB i :: Unsigned 5)
        in Just (HeadBeat (KeyScale (unpack (slice d10 d0 s)) (signExtend (unpack (slice d15 d11 s) :: Signed 5)) (i == 0) (i + 1 == resize patches)) b)
      _ -> Nothing) <$> arriving <*> route <*> pieceNumber <*> beatNumber <*> keyScaleWords <*> valueScaleWords <*> setting
  attended = attention (pure Elements64) ((\qs h -> map (!! h) qs) <$> queryScales <*> headIn) headBeat (Engine.sums <$> engineResults)

  -- ---------------------------------------------------------------------------------------------------------------------
  -- Vector unit: words from the memories, one group per cycle

  feeder :: Signal dom (Unsigned 3, Unsigned 2, Unsigned 11)
  feeder = register (0, 0, 0) (nextFeed <$> beginning <*> stepNow <*> feeder <*> (Vector.ready <$> vectorOut) <*> room <*> groupNow)
  issue = (\b s f ok -> if b then Nothing else feederIssue s f ok) <$> beginning <*> stepNow <*> feeder <*> room
  room = (< 24) <$> queued

  -- Lane, phase, number. A lane of 4 means the step has issued everything.
  nextFeed b s (l, ph, i) r ok g
    | b = (0, 0, 0)
    | l == 4 = (l, ph, i)
    | otherwise = case s of
        FirstNorm -> norm
        SecondNorm -> norm
        MergerNorm -> norm
        Embedded | not ok -> (l, ph, i)
                 | otherwise -> plain 255
        Emission | not ok -> (l, ph, i)
             | i /= 639 -> (l, 0, i + 1)
             | resize l == g .&. 3 -> (4, 0, 0)   -- the last image vector of the group
             | otherwise -> (l + 1, 0, 0)
        Rotating | not ok -> (l, ph, i)
                 | ph == 0 -> if i == 31 * 32 + 16 then (l, 1, 0) else if i .&. 31 == 16 then (l, 0, (i .&. complement 31) + 32) else (l, 0, i + 1)
                 | otherwise -> if i == 255 then (l + 1, 0, 0) else (l, 1, i + 1)
        Attended -> plain 255
        Residual -> plain 255
        Activation -> plain 1023
        Final | not ok -> (l, ph, i)
              | otherwise -> plain 255
        _ -> (l, ph, i)
   where
    plain n = if i == n then (l + 1, 0, 0) else (l, 0, i + 1)
    norm = case ph of
      0 -> if i == 255 then (l, 1, 0) else (l, 0, i + 1)
      1 -> if i < 5 then (l, 1, i + 1) else if r then (l, 2, 0) else (l, 1, i)
      _ -> if i == 255 then (l + 1, 0, 0) else (l, 2, i + 1)
  feederIssue s (l, ph, i) ok
    | l == 4 = Nothing
    | otherwise = case s of
        FirstNorm -> norm
        SecondNorm -> norm
        MergerNorm -> norm
        Embedded | ok -> Just (Issue lane' (Plain Addition) (resize i) 0 (i == 255))
        Emission | ok -> Just (Issue lane' Emitting (resize i) 0 False)
        Rotating | not ok -> Nothing
                 | ph == 0 -> Just (rotation (i `shiftR` 5) (i .&. 31))   -- head above, its 17 cycles below
                 | otherwise -> Just (Issue lane' (Plain Addition) (512 + resize i) 0 False)
        Attended -> Just (Issue lane' (Plain Addition) (resize i) 0 (i == 255))
        Residual -> Just (Issue lane' (Plain Addition) (resize i) 0 (i == 255))
        Activation -> Just (Issue lane' (Plain (Curve Gelu)) (resize i) 0 (i == 1023))
        Final | ok -> Just (Issue lane' (Plain Addition) (resize i) 0 (i == 255))
        _ -> Nothing
   where
    lane' = truncateB l
    norm = case ph of
      0 -> Just (Issue lane' (Plain (Measurement Elements2048)) (resize i) 0 (i == 255))
      1 -> Nothing
      _ -> Just (Issue lane' (Plain Normalisation) (resize i) 0 (i == 255))
    -- 17 cycles for a head: words A and B of 8 pairs, and one more for the last group.
    rotation hh c =
      let base = resize (hh `shiftR` 4) * 256 + resize (hh .&. 15) * 16 :: Unsigned 10
          m = resize (c `shiftR` 1) :: Unsigned 10
      in if c == 16 then Issue lane' Second 0 15 False
         else if even c then Issue lane' (if c == 0 then Capturing else CapturingSecond) (base + m) (truncateB c - 1) False
         else Issue lane' First (base + m + 8) (truncateB (c - 1)) False

  issue1 = pipe Nothing issue
  readWide = maybe 0 word <$> issue
  readWord = truncateB <$> readWide :: Signal dom (Unsigned 8)
  wide1 = (\is ws -> maybe (repeat 0) (\x -> ws !! lane x) is) <$> issue1 <*> bundle wideWords
  hidden1 = (\is hs -> maybe (repeat 0) (\x -> hs !! lane x) is) <$> issue1 <*> bundle hiddenWords
  pairA = register (repeat 0) ((\is w old -> case tag <$> is of { Just Capturing -> w; Just CapturingSecond -> w; _ -> old }) <$> issue1 <*> wide1 <*> pairA)
  pairB = register (repeat 0) ((\is w old -> case tag <$> is of { Just First -> w; _ -> old }) <$> issue1 <*> wide1 <*> pairB)
  groups = (\s is w h a b wt bs angles ms -> is >>= \x ->
      let l = lane x
          other = if s == Residual || s == Final || s == Embedded then h else repeat 0
          firsts p q = p !! (0 :: Index 4) :> q !! (0 :: Index 4) :> p !! (1 :: Index 4) :> q !! (1 :: Index 4) :> Nil
          seconds p q = p !! (2 :: Index 4) :> q !! (2 :: Index 4) :> p !! (3 :: Index 4) :> q !! (3 :: Index 4) :> Nil
          rotated v = Just (Vector.Group Vector.Rotation v angles (repeat 0) 0 False)
      in case tag x of
        Plain (Measurement n) -> Just (Vector.Group (Measurement n) h (repeat 0) (repeat 0) (ms !! l) (closing x))
        Plain Normalisation -> Just (Vector.Group Normalisation h wt bs (ms !! l) (closing x))
        Plain o -> Just (Vector.Group o w other (repeat 0) 0 (closing x))
        Capturing -> Nothing
        First -> rotated (firsts a w)
        CapturingSecond -> rotated (seconds a b)
        Second -> rotated (seconds a b)
        Emitting -> Nothing)
    <$> stepNow <*> issue1 <*> wide1 <*> hidden1 <*> pairA <*> pairB <*> weightWords <*> biasWords <*> angleWords <*> means
  -- A register in front: the words come straight out of block RAMs, and the vector unit uses them as addresses of its tables.
  vectorOut = vectorUnit (register Nothing groups)

  -- Results of the vector unit, in the order of the groups.
  resultCount = counter (isJust <$> (Vector.results <$> vectorOut)) :: Signal dom (Unsigned 13)
  -- (patch, position) of an event among the four patches, counted instead of divided.
  placeCounter :: Unsigned 10 -> Signal dom Bool -> Signal dom (Unsigned 2, Unsigned 10)
  placeCounter period event = c
   where c = register (0, 0) ((\b e (l, q) -> if b then (0, 0) else if not e then (l, q) else if q + 1 == period then (l + 1, 0) else (l, q + 1))
                              <$> beginning <*> event <*> c)
  resultPlace = placeCounter 768 (isJust <$> (Vector.results <$> vectorOut))
  smallPlace = placeCounter 768 (isJust <$> small)
  scalePlace = placeCounter 48 (isJust <$> scales)
  meanCount = counter (isJust <$> (Vector.mean <$> vectorOut)) :: Signal dom (Unsigned 3)
  residualWrite = (\s r n -> if s /= Residual then Nothing else (\(v, _) -> (truncateB (n `shiftR` 8) :: Unsigned 2, truncateB n :: Unsigned 8, v)) <$> r)
                  <$> stepNow <*> (Vector.results <$> vectorOut) <*> resultCount
  residualMean = (\s m -> s == Residual && isJust m) <$> stepNow <*> (Vector.mean <$> vectorOut)
  meanPlace = (\n m -> (truncateB n :: Unsigned 2, fromMaybe 0 m)) <$> meanCount <*> (Vector.mean <$> vectorOut)

  -- To INT8. Blocks of 128 values, or of 64 for Q, K and V.
  converterInput = (\s r n (_, q) -> r >>= \(v, _) -> case s of
      Rotating -> let kind = q `shiftR` 8 in
                  Just (Converter.Group v (kind /= 0) (q .&. 15 == 15) (q .&. 15 == 15))
      _ | s `elem` (FirstNorm :> SecondNorm :> Attended :> Nil) -> Just (Converter.Group v False (n .&. 31 == 31) (n .&. 255 == 255))
        | s == Activation || s == MergerNorm -> Just (Converter.Group v False (n .&. 31 == 31) (n .&. 1023 == 1023))
        | otherwise -> Nothing) <$> stepNow <*> (Vector.results <$> vectorOut) <*> resultCount <*> resultPlace
  (small, scales, _) = converter converterInput
  smallCount = counter (isJust <$> small) :: Signal dom (Unsigned 13)
  scaleCount = counter (isJust <$> scales) :: Signal dom (Unsigned 8)

  -- INT8 values for the engine: 16 groups make a half block. The merger's norm fills the lane of its image vector.
  -- Vectors of 1,024 groups (4,096 values), or of 256: shifts and masks instead of divisions.
  long = (\s -> s == Activation || s == MergerNorm) <$> stepNow
  vectorOf b n = n `shiftR` (if b then 10 else 8) :: Unsigned 13
  withinVector b n = n .&. (if b then 1023 else 255) :: Unsigned 13
  blockVector b n = n `shiftR` (if b then 5 else 3) :: Unsigned 8
  withinBlocks b n = n .&. (if b then 31 else 7) :: Unsigned 8
  laneOf :: Signal dom (Unsigned 13) -> Signal dom (Unsigned 2)
  laneOf n = (\s g x -> if s == MergerNorm then truncateB g else truncateB x) <$> stepNow <*> groupNow <*> n
  toEngine = (/= Rotating) <$> stepNow
  packer = register (repeat (repeat 0)) ((\v n old -> maybe old (\x -> replace (truncateB n :: Unsigned 4) x old) v) <$> small <*> smallCount <*> packer)
             :: Signal dom (Vec 16 (Vec 4 (Signed 8)))
  convertedVector = (\e v n b p l -> if not e then Nothing else v >>= \x ->
      let w = withinVector b n in if truncateB w /= (15 :: Unsigned 4) then Nothing
      else Just (l, lsb (w `shiftR` 4), truncateB (w `shiftR` 5), concat (init p :< x)))
    <$> toEngine <*> small <*> smallCount <*> long <*> packer <*> laneOf (vectorOf <$> long <*> smallCount)
  scaleLane = laneOf ((\b n -> extend (blockVector b n)) <$> long <*> scaleCount)
  -- Colours have a fixed scale, written with the first half of each block.
  colourMantissa = (\o i l b -> o >>= \_ -> if lsb i == 0 then Just (l, b, pixelMantissa) else Nothing)
                   <$> arrivedAt RouteColours <*> beatNumber <*> lanePiece <*> colourBlock
  mantissaWrite = (<|>) <$> colourMantissa <*> ((\e s n b l -> if not e then Nothing else (\x -> (l, resize (withinBlocks b n), Converter.mantissa x)) <$> s)
                  <$> toEngine <*> scales <*> scaleCount <*> long <*> scaleLane)
                  :: Signal dom (Maybe (Unsigned 2, Unsigned 5, Unsigned 16))
  powerWrite = (\e s -> if e then (\x -> if Converter.final x then Just ((), Converter.power x) else Nothing) =<< s else Nothing) <$> toEngine <*> scales
  powerLane = scaleLane

  -- Q, K and V to DRAM. Rotated heads come in pairs: elements 2j, 2j + 32, 2j + 1, 2j + 33.
  headBytes = register (repeat 0) (fst <$> headPacked)
  headPacked = (\v (lp, q) old -> case v of
      Nothing -> (old, Nothing)
      Just x ->
        let j = resize (q .&. 15) :: Unsigned 6
            slots = if q < 512 then 2 * j :> 2 * j + 32 :> 2 * j + 1 :> 2 * j + 33 :> Nil else map (4 * j +) (0 :> 1 :> 2 :> 3 :> Nil)
            new = foldl (\acc (p, y) -> replace p y acc) old (zip slots x)
        in (new, if j == 15 then Just (lp, truncateB (q `shiftR` 4) :: Unsigned 6, new) else Nothing))
    <$> (mux toEngine (pure Nothing) small) <*> smallPlace <*> headBytes
  -- Addresses that change only with the group or the settings, calculated ahead in registers, so that no write multiplies. They are
  -- one cycle late after a change; the first write of a step comes much later.
  places = register (repeat (Place 0 0 0 0 0 0 0)) ((\st g -> map (\l ->
      let pt = resize (patchOf g l) :: Address
      in Place pt (hiddenAt st + 65 * pt) (queriesAt st + 17 * pt) (vectorsAt st + 160 * (resize (g .&. complement 3) + resize l))
               (anglesAt st + 4 * pt) (positionsAt st + 64 * pt) (coloursAt st + 12 * pt))
      (map fromIntegral (indicesI :: Vec 4 (Index 4)))) <$> setting <*> groupNow)
  strides = register (repeat (0, 0)) ((\st -> map (\h -> (fromIntegral h * resize (patches st), fromIntegral h * scaleBeats st)) (indicesI :: Vec 16 (Index 16)))
                                       <$> setting) :: Signal dom (Vec 16 (Address, Address))
  headWrite = (\h st ps ss -> h >>= \(l, hq, bs) ->
      let Place{patch = pt, query} = ps !! l
          kind = hq `shiftR` 4
          hd = truncateB hq :: Unsigned 4
          stride = fst (ss !! hd)
          address = case kind of
            0 -> query + resize hd
            1 -> keysAt st + stride + pt
            _ -> valuesAt st + stride + pt
      in Just (Write address maxBound (pack (reverse bs))))
    <$> headReady <*> setting <*> places <*> strides
  -- A register between the packing of the bytes and the address.
  headReady = register Nothing (snd <$> headPacked)
  -- Scales: the 16 of Q in one beat per patch; those of K and V one by one, 16 bits each.
  queryBuffer = register (repeat 0) ((\s (_, hq) old -> case s of
      Just x | hq < 16 -> replace (truncateB hq :: Unsigned 4) (resize (pack (Converter.power x)) `shiftL` 16 .|. resize (pack (Converter.mantissa x))) old
      _ -> old) <$> mux toEngine (pure Nothing) scales <*> scalePlace <*> queryBuffer) :: Signal dom (Vec 16 (BitVector 32))
  scaleWrite = (\e s (l, hq) st g qb ps ss -> if e then Nothing else s >>= \x ->
      let Place{patch = pt, query} = ps !! l
          small16 = (truncateB (pack (Converter.power x)) :: BitVector 5) ++# (truncateB (pack (Converter.mantissa x)) :: BitVector 11)
          entryPlace = truncateB (patchOf g l) :: Unsigned 5
          mask = (3 :: BitVector 64) `shiftL` (2 * fromIntegral entryPlace)
          placeIn r = r + snd (ss !! (truncateB hq :: Unsigned 4)) + (pt `shiftR` 5)
      in if hq < 16 then (if hq == 15 then Just (Write (query + 16) maxBound
                                                (pack (reverse (replace (15 :: Index 16) (resize (pack (Converter.power x)) `shiftL` 16 .|. resize (pack (Converter.mantissa x))) qb)))) else Nothing)
         else Just (Write (placeIn (if hq < 32 then keyScalesAt st else valueScalesAt st)) mask (pack (repeat small16 :: Vec 32 (BitVector 16)))))
    <$> toEngine <*> scales <*> scalePlace <*> setting <*> groupNow <*> queryBuffer <*> places <*> strides

  -- x after the layer, four groups to a beat, and its mean.
  hiddenBeats = register (repeat (repeat 0)) ((\r n old -> maybe old (\(v, _) -> replace (truncateB n :: Unsigned 2) v old) r) <$> finalResults <*> resultCount <*> hiddenBeats)
  finalResults = (\s r -> if s == Final || s == Embedded then r else Nothing) <$> stepNow <*> (Vector.results <$> vectorOut)
  hiddenWrite = (\r n b ps -> r >>= \(v, _) -> if truncateB n /= (3 :: Unsigned 2) then Nothing else
      Just (Write (hidden (ps !! (truncateB (n `shiftR` 8) :: Unsigned 2)) + resize ((n .&. 255) `shiftR` 2)) maxBound (pack (reverse (concat (init b :< v))))))
    <$> finalResults <*> resultCount <*> hiddenBeats <*> places
  meanWrite = (\s m n ps -> if s /= Final && s /= Embedded then Nothing else m >>= \x ->
      Just (Write (hidden (ps !! (truncateB n :: Unsigned 2)) + 64) maxBound (resize (pack x))))
    <$> stepNow <*> (Vector.mean <$> vectorOut) <*> meanCount <*> places

  -- Image vectors: four words of the wide memory make a beat. Lane n of the last group of four holds image vector n of the four.
  emission = (\is -> is >>= \x -> if tag x == Emitting then Just x else Nothing) <$> issue1
  emissionBuffer = register (repeat (repeat 0)) ((\e w old -> maybe old (\x -> replace (truncateB (word x) :: Unsigned 2) w old) e) <$> emission <*> wide1 <*> emissionBuffer)
               :: Signal dom (Vec 4 Group)
  emissionWrite = (\e w b ps -> e >>= \x -> if truncateB (word x) /= (3 :: Unsigned 2) then Nothing else
      Just (Write (vector (ps !! lane x) + resize (word x `shiftR` 2)) maxBound (pack (reverse (concat (init b :< w))))))
    <$> emission <*> wide1 <*> emissionBuffer <*> places
  emissionCount = counter (isJust <$> emissionWrite) :: Signal dom (Unsigned 10)

  -- ---------------------------------------------------------------------------------------------------------------------
  -- Writes wait in a queue. Two can arise in one cycle: the second waits one cycle in a register.

  -- A register first: the addresses are calculated in the cycle before.
  firstWrite = register Nothing ((\a b c -> (a <|> b <|> c)) <$> headWrite <*> hiddenWrite <*> emissionWrite)
  secondWrite = register Nothing ((\a b -> (a <|> b)) <$> scaleWrite <*> meanWrite)
  waitingWrite = register Nothing ((\f s w -> case (f, w) of
      (Just _, Just _) -> w
      (Just _, Nothing) -> s
      (Nothing, Just _) -> s
      _ -> Nothing) <$> firstWrite <*> secondWrite <*> waitingWrite)
  pushed = (\f s w -> (f <|> w <|> s)) <$> firstWrite <*> secondWrite <*> waitingWrite
  writeIn = register (0 :: Unsigned 6) ((\p n -> if isJust p then n + 1 else n) <$> pushed <*> writeIn)
  writeOut = register (0 :: Unsigned 6) ((\o a n -> if isJust o && a then n + 1 else n) <$> writes <*> writeAccepted memory <*> writeOut)
  queue = asyncRam d64 writeOut ((\p n -> (,) n <$> p) <$> pushed <*> writeIn)
  writes = (\i o q -> if i == o then Nothing else Just q) <$> writeIn <*> writeOut <*> queue
  queued = (-) <$> writeIn <*> writeOut
  writesDone = (\q w f s h -> q == 0 && not (isJust w) && not (isJust f) && not (isJust s) && not (isJust h))
               <$> queued <*> waitingWrite <*> firstWrite <*> secondWrite <*> headReady

  -- ---------------------------------------------------------------------------------------------------------------------
  -- When a step is finished

  finishedNow = (\s received spare rows heads' sc vc rc mc wd vis em g -> case s of
      Idle -> False
      StemConstants -> received && spare
      StemRead -> received && spare
      Embedded -> rc == 1024 && mc == 4 && wd
      MergerConstants -> received && spare
      MergerRead -> received && spare
      MergerNorm -> sc == 32 && vc == 1024
      Emission -> em == 160 * (resize (g .&. 3) + 1) && wd
      FirstConstants -> received && spare
      SecondConstants -> received && spare
      FirstRead -> received && spare
      SecondRead -> received && spare
      FirstNorm -> sc == 32 && vc == 1024
      SecondNorm -> sc == 32 && vc == 1024
      Attended -> sc == 32 && vc == 1024
      Activation -> sc == 128 && vc == 4096
      Product m -> resize rows == rowCount m
      Attending -> rows == 1024
      Rotating -> sc == 192 && vc == 3072 && heads'
      Residual -> rc == 1024 && mc == 4
      Final -> rc == 1024 && mc == 4 && wd
      Settling -> wd && vis)
    <$> stepNow <*> allReceived <*> splitterFree <*> rowCounter <*> (not . isJust <$> waitingWrite) <*> scaleCount <*> smallCount
        <*> resultCount <*> meanCount <*> writesDone <*> written memory <*> emissionCount <*> groupNow

-- | Where the values of one patch of the group go in DRAM.
data Place = Place
  { patch  :: Address
  , hidden :: Address   -- ^ its x
  , query  :: Address   -- ^ its Q
  , vector :: Address   -- ^ the image vector of its lane, at the end
  , angles :: Address   -- ^ its cos and sin
  , position :: Address -- ^ its learned position
  , colour :: Address
  } deriving (Generic, NFDataX, Show, Eq)

data Route
  = RouteNowhere
  | RouteExponents
  | RouteSplit Destination (Unsigned 10)
  | RouteMean
  | RouteQuery
  | RouteQueryScales
  | RouteColours
  | RouteEngine
  | RouteKeyScales
  | RouteValueScales
  | RouteHead
  deriving (Generic, NFDataX, Show, Eq)

-- | The whole encoder alone, for Vivado: the sequencer and its four blocks, with registers on all ports.
{-# ANN encoderTop
  (Synthesize
    { t_name   = "encoder"
    , t_inputs = [ PortName "clk", PortName "rst", PortName "en", PortName "start"
                 , PortName "burst_accepted", PortName "incoming", PortName "write_accepted", PortName "written" ]
    , t_output = PortProduct "" [ PortName "progress", PortName "burst", PortName "taken", PortName "write_request" ]
    }) #-}
{-# OPAQUE encoderTop #-}
encoderTop
  :: Clock System -> Reset System -> Enable System
  -> Signal System (Maybe Start)
  -> Signal System Bool -> Signal System (Maybe Beat) -> Signal System Bool -> Signal System Bool
  -> (Signal System Progress, Signal System (Maybe Burst), Signal System Bool, Signal System (Maybe Write))
encoderTop = exposeClockResetEnable $ \s a i w v ->
  let (progress, Requests b t r) = layers (register Nothing s) (Memory (register False a) (register Nothing i) (register False w) (register False v))
  in (register (Progress Idle 0 0) progress, register Nothing b, register False t, register Nothing r)

-- | The whole encoder for Verilator, with the memory of tools/encoder-simulator.cpp: no registers on the ports, so that the memory sees
-- the same signals as in the test in Haskell.
{-# ANN encoderSimulationTop
  (Synthesize
    { t_name   = "encoder_simulation"
    , t_inputs = [ PortName "clk", PortName "rst", PortName "en", PortName "start"
                 , PortName "burst_accepted", PortName "incoming", PortName "write_accepted", PortName "written" ]
    , t_output = PortProduct "" [ PortName "busy", PortName "layer", PortName "group", PortName "burst", PortName "taken", PortName "write_request" ]
    }) #-}
{-# OPAQUE encoderSimulationTop #-}
encoderSimulationTop
  :: Clock System -> Reset System -> Enable System
  -> Signal System (Maybe Start)
  -> Signal System Bool -> Signal System (Maybe Beat) -> Signal System Bool -> Signal System Bool
  -> (Signal System Bool, Signal System (Unsigned 5), Signal System (Unsigned 9), Signal System (Maybe Burst), Signal System Bool, Signal System (Maybe Write))
encoderSimulationTop = exposeClockResetEnable $ \s a i w v ->
  let (progress, Requests b t r) = layers s (Memory a i w v)
  in ((/= Idle) . step <$> progress, layer <$> progress, group <$> progress, b, t, r)
