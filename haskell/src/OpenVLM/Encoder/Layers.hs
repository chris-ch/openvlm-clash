-- | The layers of the image encoder: runs the order of work of doc/encoder-order.md on the blocks of the encoder, with the
-- memories between them. The software only starts it and says where things lie in DRAM.
--
-- > DRAM -> engine -> wide memory -> vector unit -> INT8 converter -> engine memories
-- >    \-> attention unit -/       \-> hidden memory, DRAM            \-> Q, K, V to DRAM
--
-- A layer has two halves. First every group of four patches makes its Q, K and V; then every group goes through attention and the
-- feed-forward network. Values of all patches stay in DRAM; on the chip are only those of four patches.
module OpenVLM.Encoder.Layers
  ( Address, Burst(..), Write(..), Start(..), Memory(..), Requests(..), Step(..), Matrix(..), Progress(..), layerBeats, layers
  ) where

import Clash.Prelude
import Data.Maybe (fromMaybe, isJust)
import OpenVLM.Attention.Scores (HeadSize(..), KeyScale(KeyScale), QueryScale)
import OpenVLM.Attention.Unit (HeadBeat(..), attention)
import qualified OpenVLM.Attention.Unit as Attention
import OpenVLM.Converter (converter)
import qualified OpenVLM.Converter as Converter
import OpenVLM.Encoder.VectorUnit (Operation(..), vectorUnit)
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

-- | Where things lie. Weights: one block of 'layerBeats' for each layer. Hidden state: 64 beats for each patch and one with its
-- mean. Angles: 4 beats for each patch. Q: 16 beats for each patch and one with its scales. K and V: head after head, one beat
-- for each patch. Scales of K and V: head after head, 32 in a beat.
data Start = Start
  { patches     :: Unsigned 11   -- ^ a multiple of 4, at most 1,024
  , layerCount  :: Unsigned 5
  , weightsAt   :: Address
  , hiddenAt    :: Address
  , anglesAt    :: Address
  , queriesAt   :: Address
  , keysAt      :: Address
  , valuesAt    :: Address
  , keyScalesAt :: Address
  , valueScalesAt :: Address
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

data Matrix = Qkv | Output | Up | Down
  deriving (Generic, NFDataX, Show, Eq)

-- | Where the work is, for the software and for tests.
data Progress = Progress
  { step  :: Step
  , layer :: Unsigned 5
  , group :: Unsigned 9   -- ^ of four patches
  } deriving (Generic, NFDataX, Show, Eq)

data Step
  = Idle
  | FirstConstants     -- ^ exponents and the first norm of a layer
  | FirstRead          -- ^ x, mean and angles of four patches
  | FirstNorm
  | Product Matrix
  | Rotating           -- ^ Q and K rotated, and V; all to INT8 and to DRAM
  | Flush              -- ^ until all writes are visible
  | SecondConstants
  | SecondRead         -- ^ x, mean and Q of four patches
  | Attending
  | Attended           -- ^ the results of attention to INT8
  | Residual           -- ^ output + x, to the hidden memory
  | SecondNorm
  | Activation         -- ^ GELU, to INT8
  | Final              -- ^ fc2 + x, to DRAM
  deriving (Generic, NFDataX, Show, Eq)

-- | What the vector unit does with the words it is given, one cycle after their address.
data Tag
  = Plain Operation
  | Capture            -- ^ keep the first word of a pair for the rotation
  | First              -- ^ rotate the first halves of a pair, keep the second word
  | CaptureSecond      -- ^ rotate the second halves, and keep the first word of the next pair
  | Second             -- ^ rotate the second halves, without reading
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
  -- Program

  setting = register (Start 4 1 0 0 0 0 0 0 0 0) ((\s st old -> if st == Idle then fromMaybe old s else old) <$> start <*> stepNow <*> setting)

  state :: Signal dom (Step, Unsigned 5, Unsigned 9)
  state = register (Idle, 0, 0) nextState
  nextState = advance <$> state <*> start <*> done <*> setting
  stepNow = (\(s, _, _) -> s) <$> state
  layerNow = (\(_, l, _) -> l) <$> state
  groupNow = (\(_, _, g) -> g) <$> state

  advance (s, l, g) starting finished Start{patches, layerCount} = case s of
    Idle -> if isJust starting then (FirstConstants, 0, 0) else (s, l, g)
    _ | not finished -> (s, l, g)
    FirstConstants  -> (FirstRead, l, g)
    FirstRead       -> (FirstNorm, l, g)
    FirstNorm       -> (Product Qkv, l, g)
    Product Qkv     -> (Rotating, l, g)
    Rotating        -> if lastGroup then (Flush, l, 0) else (FirstRead, l, g + 1)
    Flush           -> if g == 0 then (SecondConstants, l, 0) else if l + 1 == layerCount then (Idle, 0, 0) else (FirstConstants, l + 1, 0)
    SecondConstants -> (SecondRead, l, g)
    SecondRead      -> (Attending, l, g)
    Attending       -> (Attended, l, g)
    Attended        -> (Product Output, l, g)
    Product Output  -> (Residual, l, g)
    Residual        -> (SecondNorm, l, g)
    SecondNorm      -> (Product Up, l, g)
    Product Up      -> (Activation, l, g)
    Activation      -> (Product Down, l, g)
    Product Down    -> (Final, l, g)
    Final           -> if lastGroup then (Flush, l, 1) else (SecondRead, l, g + 1)
   where lastGroup = extend g * 4 + 4 == patches

  -- The first cycle of every step. Counters of a step start from 0 there.
  begin = register False ((\old new -> old /= new) <$> state <*> nextState)
  done = (&&) <$> (not <$> begin) <*> finishedNow
  -- A counter of events within a step.
  within :: KnownNat n => Signal dom Bool -> Signal dom (Unsigned n)
  within event = n where n = register 0 ((\b e x -> if b then 0 else if e then x + 1 else x) <$> begin <*> event <*> n)

  patchOf :: Unsigned 9 -> Unsigned 2 -> Unsigned 11
  patchOf g p = extend g * 4 + extend p
  scaleBeats Start{patches} = resize ((patches + 31) `shiftR` 5) :: Address

  -- ---------------------------------------------------------------------------------------------------------------------
  -- Reading from DRAM: every step reads a list of pieces.

  piece :: Step -> Start -> Unsigned 5 -> Unsigned 9 -> Unsigned 7 -> Maybe (Address, Unsigned 17)
  piece s st@Start{..} l g k = case s of
    FirstConstants  | k == 0 -> Just (layerAt, 129)
    SecondConstants | k == 0 -> Just (layerAt + 129, 128)
    FirstRead       | k < 8  -> Just (if even k then (hiddenOf, 65) else (anglesAt + 4 * patchAt, 4))
    SecondRead      | k < 8  -> Just (if even k then (hiddenOf, 65) else (queriesAt + 17 * patchAt, 17))
    Product m       | k == 0 -> Just (layerAt + offset m, rowCount m * (if m == Down then 35 else 9))
    Attending       | k < 64 -> Just (case k .&. 3 of
                                   0 -> (keyScalesAt + headNumber * blocks, resize blocks)
                                   1 -> (valueScalesAt + headNumber * blocks, resize blocks)
                                   2 -> (keysAt + headNumber * resize patches, resize patches)
                                   _ -> (valuesAt + headNumber * resize patches, resize patches))
    _ -> Nothing
   where
    layerAt = weightsAt + resize l * layerBeats
    patchAt = resize (patchOf g (truncateB (k `shiftR` 1))) :: Address
    hiddenOf = hiddenAt + 65 * patchAt
    headNumber = resize (k `shiftR` 2) :: Address
    blocks = scaleBeats st
  offset m = case m of { Qkv -> 257; Output -> 27905; Up -> 37121; Down -> 73985 }
  rowCount :: Matrix -> Unsigned 17
  rowCount m = case m of { Qkv -> 3072; Output -> 1024; Up -> 4096; Down -> 1024 }
  pieceNow k = piece <$> stepNow <*> setting <*> layerNow <*> groupNow <*> k

  -- Bursts of at most 64 beats.
  reader :: Signal dom (Unsigned 7, Address, Unsigned 17)
  reader = register (0, 0, 0) (readNext <$> begin <*> reader <*> burstAccepted memory <*> pieceNow ((\(k, _, _) -> k) <$> reader)
                                        <*> pieceNow ((\(k, _, _) -> k + 1) <$> reader) <*> pieceNow (pure 0))
  readNext b (k, address, left) accepted _ following firstPiece
    | b = maybe (0, 0, 0) (\(a, n) -> (0, a, n)) firstPiece
    | left == 0 = (k, address, left)   -- everything asked for: the piece counter must not wrap around and read again
    | accepted && left <= 64 = maybe (k + 1, 0, 0) (\(a, n) -> (k + 1, a, n)) following
    | accepted = (k, address + 64, left - 64)
    | otherwise = (k, address, left)
  bursts = (\b (_, address, left) -> if b || left == 0 then Nothing else Just (Burst address (resize (min 64 left))))
           <$> begin <*> reader

  -- The beats in the order of the pieces.
  receiver :: Signal dom (Unsigned 7, Unsigned 17)
  receiver = register (0, 0) ((\b t (k, i) n -> if b then (0, 0) else if not t then (k, i) else
                                 if Just (i + 1) == fmap snd n then (k + 1, 0) else (k, i + 1))
                              <$> begin <*> taken' <*> receiver <*> pieceNow (fst <$> receiver))
  pieceNumber = fst <$> receiver
  beatNumber = snd <$> receiver
  allReceived = (\b p -> not b && not (isJust p)) <$> begin <*> pieceNow (fst <$> receiver)

  elementsOf :: Beat -> Vec 16 (Signed 32)
  elementsOf b = reverse (bitCoerce b)
  groupsOf :: Beat -> Vec 4 Group
  groupsOf = unconcat d4 . elementsOf
  bytesOf :: Beat -> Vec 64 (Signed 8)
  bytesOf b = reverse (bitCoerce b)

  -- Where the incoming beat goes.
  arriving = incoming memory
  route = (\s k i -> case s of
      FirstConstants | i == 0 -> RouteExponents
                     | i <= 64 -> RouteSplit ToWeights (resize (i - 1) * 4)
                     | otherwise -> RouteSplit ToBiases (resize (i - 65) * 4)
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
      _ -> RouteNowhere) <$> stepNow <*> pieceNumber <*> beatNumber
  lanePiece = truncateB . (`shiftR` 1) <$> pieceNumber :: Signal dom (Unsigned 2)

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
  angleWords = register (repeat (repeat (repeat 0))) ((\s old -> maybe old (\(l, w, g) -> replace l (replace (truncateB w :: Unsigned 4) g (old !! l)) old) s)
                                                      <$> splitOf ToAngles <*> angleWords) :: Signal dom (Vec 4 (Vec 16 Group))

  -- x of four patches. Written from DRAM or by the residual addition.
  hiddenWords = map hiddenBank indicesI
  hiddenBank :: Index 4 -> Signal dom Group
  hiddenBank n = blockRam (replicate d256 (repeat 0)) readWord (mux (isJust <$> splitOf ToHidden)
                   ((\s -> s >>= \(l, w, g) -> if l == fromIntegral n then Just (truncateB w, g) else Nothing) <$> splitOf ToHidden)
                   ((\r -> r >>= \(l, w, g) -> if l == fromIntegral n then Just (w, g) else Nothing) <$> residualWrite))

  -- Results of a matrix or of attention: one row gives a value for each of four patches; four rows make a word of each patch.
  rowCounter = within (isJust <$> rowResults) :: Signal dom (Unsigned 13)
  rowResults = (\s r a -> case s of { Attending -> snd <$> a; Product _ -> r; _ -> Nothing }) <$> stepNow <*> (Engine.outputs <$> engineResults) <*> (Attention.results <$> attended)
  rowBuffer = register (repeat (repeat 0)) ((\r n old -> maybe old (\v -> replace (truncateB n :: Unsigned 2) v old) r) <$> rowResults <*> rowCounter <*> rowBuffer)
                :: Signal dom (Vec 4 (Vec 4 (Signed 32)))
  wideWrite = (\r n b -> r >>= \v -> if truncateB n == (3 :: Unsigned 2) then Just (truncateB (n `shiftR` 2) :: Unsigned 10, transpose (init b :< v)) else Nothing)
              <$> rowResults <*> rowCounter <*> rowBuffer
  wideWords = map (\n -> blockRam (replicate d1024 (repeat 0)) readWide (fmap (\(w, ws) -> (w, ws !! n)) <$> wideWrite)) (indicesI :: Vec 4 (Index 4))

  -- INT8 inputs of the engine: for each patch two halves of 64 values per block of 128, and a mantissa per block.
  vectorWrite :: Signal dom (Maybe (Unsigned 2, Bit, Unsigned 5, Vec 64 (Signed 8)))
  vectorWrite = (\a i l c -> case a of
      Just b -> Just (l, lsb i, truncateB (i `shiftR` 1), bytesOf b)
      Nothing -> c) <$> arrivedAt RouteQuery <*> beatNumber <*> lanePiece <*> convertedVector
  halves = map (\n -> map (\h -> blockRam (replicate d32 (repeat 0)) engineAddress
                   ((\w -> w >>= \(l, h', a, v) -> if l == fromIntegral n && h' == h then Just (a, v) else Nothing) <$> vectorWrite))
                   (0 :> 1 :> Nil)) (indicesI :: Vec 4 (Index 4))
  mantissaWords = map (\n -> pipe 0 (asyncRam d32 (truncateB <$> engineRequest)
                     ((\w -> w >>= \(l, b, m) -> if l == fromIntegral n then Just (b, m) else Nothing) <$> mantissaWrite))) (indicesI :: Vec 4 (Index 4))
  vectorPowers = register (repeat 0) ((\p l old -> maybe old (\(_, e) -> replace l e old) p) <$> powerWrite <*> powerLane <*> vectorPowers) :: Signal dom (Vec 4 (Signed 6))

  -- ---------------------------------------------------------------------------------------------------------------------
  -- Engine and attention

  matrixNow = (\case { Product m -> m; _ -> Qkv }) <$> stepNow
  engineRow = (\s m -> case s of
      Attending -> Row KeyQuery 0 1
      _ | m == Down -> Row Weights 3 32
        | otherwise -> Row Weights 1 8) <$> stepNow <*> matrixNow
  amounts = (\m es ps -> map (\p -> fromIntegral (extend p - (es !! (case m of { Qkv -> 0; Output -> 1; Up -> 2; Down -> 3 :: Index 4 })) :: Signed 8)) ps)
            <$> matrixNow <*> exponents <*> vectorPowers
  engineBeats = (\s a k -> case s of { Attending -> k; Product _ -> a; _ -> Nothing }) <$> stepNow <*> arrivedAt RouteEngine <*> (Attention.keys <$> attended)
  (engineRequest, engineResults) = engine engineRow engineBeats engineVectors (bundle mantissaWords) amounts
  -- Q times K reads the block of the head that enters, and uses one half of it.
  engineAddress = (\s r h -> if s == Attending then resize (h `shiftR` 1) else truncateB r :: Unsigned 5) <$> stepNow <*> engineRequest <*> headIn
  wholeVectors = map (\hs -> (++) <$> head hs <*> last hs) halves
  half1 = pipe 0 (lsb <$> headIn)
  engineVectors = (\s h vs -> if s /= Attending then unconcat d2 vs else
                     let part v = if h == 0 then takeI v else dropI v :: Vec 64 (Signed 8)
                         pair a b = part (vs !! (a :: Index 4)) ++ part (vs !! (b :: Index 4))
                     in (pair 0 1 :> repeat 0 :> Nil) :> (pair 2 3 :> repeat 0 :> Nil) :> Nil)
                  <$> pipe Idle stepNow <*> half1 <*> bundle wholeVectors

  -- K and V of the current head, with their scales from a small memory.
  scaleMemory r = asyncRam d32 (truncateB . (`shiftR` 5) <$> beatNumber) ((\a i -> (\b -> (truncateB i :: Unsigned 5, b)) <$> a) <$> arrivedAt r <*> beatNumber)
  keyScaleWords = scaleMemory RouteKeyScales
  valueScaleWords = scaleMemory RouteValueScales
  headIn = within ((\t r k i n -> t && r == RouteHead && k .&. 3 == 3 && i + 1 == n) <$> taken' <*> route <*> pieceNumber <*> beatNumber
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
  feeder = register (0, 0, 0) (feedNext <$> begin <*> stepNow <*> feeder <*> (Vector.ready <$> vectorOut) <*> room)
  issue = (\b s f ok -> if b then Nothing else feedIssue s f ok) <$> begin <*> stepNow <*> feeder <*> room
  room = (< 24) <$> queued

  -- Lane, phase, number. A lane of 4 means the step has issued everything.
  feedNext b s (l, ph, i) r ok
    | b = (0, 0, 0)
    | l == 4 = (l, ph, i)
    | otherwise = case s of
        FirstNorm -> norm
        SecondNorm -> norm
        Rotating | not ok -> (l, ph, i)
                 | ph == 0 -> if i == 32 * 17 - 1 then (l, 1, 0) else (l, 0, i + 1)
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
      1 -> if i < 4 then (l, 1, i + 1) else if r then (l, 2, 0) else (l, 1, i)
      _ -> if i == 255 then (l + 1, 0, 0) else (l, 2, i + 1)
  feedIssue s (l, ph, i) ok
    | l == 4 = Nothing
    | otherwise = case s of
        FirstNorm -> norm
        SecondNorm -> norm
        Rotating | not ok -> Nothing
                 | ph == 0 -> Just (rotation (i `div` 17) (i `mod` 17))
                 | otherwise -> Just (Issue lane' (Plain Addition) (512 + resize i) 0 False)
        Attended -> Just (Issue lane' (Plain Addition) (resize i) 0 (i == 255))
        Residual -> Just (Issue lane' (Plain Addition) (resize i) 0 (i == 255))
        Activation -> Just (Issue lane' (Plain Gelu) (resize i) 0 (i == 1023))
        Final | ok -> Just (Issue lane' (Plain Addition) (resize i) 0 (i == 255))
        _ -> Nothing
   where
    lane' = truncateB l
    norm = case ph of
      0 -> Just (Issue lane' (Plain Measurement) (resize i) 0 (i == 255))
      1 -> Nothing
      _ -> Just (Issue lane' (Plain Normalisation) (resize i) 0 (i == 255))
    -- 17 cycles for a head: words A and B of 8 pairs, and one more for the last group.
    rotation hh c =
      let base = resize (hh `shiftR` 4) * 256 + resize (hh .&. 15) * 16 :: Unsigned 10
          m = resize (c `shiftR` 1) :: Unsigned 10
      in if c == 16 then Issue lane' Second 0 15 False
         else if even c then Issue lane' (if c == 0 then Capture else CaptureSecond) (base + m) (truncateB c - 1) False
         else Issue lane' First (base + m + 8) (truncateB (c - 1)) False

  issue1 = pipe Nothing issue
  readWide = maybe 0 word <$> issue
  readWord = truncateB <$> readWide :: Signal dom (Unsigned 8)
  wide1 = (\is ws -> maybe (repeat 0) (\x -> ws !! lane x) is) <$> issue1 <*> bundle wideWords
  hidden1 = (\is hs -> maybe (repeat 0) (\x -> hs !! lane x) is) <$> issue1 <*> bundle hiddenWords
  pairA = register (repeat 0) ((\is w old -> case tag <$> is of { Just Capture -> w; Just CaptureSecond -> w; _ -> old }) <$> issue1 <*> wide1 <*> pairA)
  pairB = register (repeat 0) ((\is w old -> case tag <$> is of { Just First -> w; _ -> old }) <$> issue1 <*> wide1 <*> pairB)
  groups = (\s is w h a b wt bs angles ms -> is >>= \x ->
      let l = lane x
          other = if s == Residual || s == Final then h else repeat 0
          firsts p q = p !! (0 :: Index 4) :> q !! (0 :: Index 4) :> p !! (1 :: Index 4) :> q !! (1 :: Index 4) :> Nil
          seconds p q = p !! (2 :: Index 4) :> q !! (2 :: Index 4) :> p !! (3 :: Index 4) :> q !! (3 :: Index 4) :> Nil
          rotated v = Just (Vector.Group Vector.Rotation v ((angles !! l) !! angle x) (repeat 0) 0 False)
      in case tag x of
        Plain Measurement -> Just (Vector.Group Measurement h (repeat 0) (repeat 0) (ms !! l) (closing x))
        Plain Normalisation -> Just (Vector.Group Normalisation h wt bs (ms !! l) (closing x))
        Plain o -> Just (Vector.Group o w other (repeat 0) 0 (closing x))
        Capture -> Nothing
        First -> rotated (firsts a w)
        CaptureSecond -> rotated (seconds a b)
        Second -> rotated (seconds a b))
    <$> stepNow <*> issue1 <*> wide1 <*> hidden1 <*> pairA <*> pairB <*> weightWords <*> biasWords <*> angleWords <*> means
  vectorOut = vectorUnit groups

  -- Results of the vector unit, in the order of the groups.
  resultCount = within (isJust <$> (Vector.results <$> vectorOut)) :: Signal dom (Unsigned 13)
  meanCount = within (isJust <$> (Vector.mean <$> vectorOut)) :: Signal dom (Unsigned 3)
  residualWrite = (\s r n -> if s /= Residual then Nothing else (\(v, _) -> (truncateB (n `shiftR` 8) :: Unsigned 2, truncateB n :: Unsigned 8, v)) <$> r)
                  <$> stepNow <*> (Vector.results <$> vectorOut) <*> resultCount
  residualMean = (\s m -> s == Residual && isJust m) <$> stepNow <*> (Vector.mean <$> vectorOut)
  meanPlace = (\n m -> (truncateB n :: Unsigned 2, fromMaybe 0 m)) <$> meanCount <*> (Vector.mean <$> vectorOut)

  -- To INT8. Blocks of 128 values, or of 64 for Q, K and V.
  converterInput = (\s r n -> r >>= \(v, _) -> case s of
      Rotating -> let q = n `mod` 768; kind = q `shiftR` 8 in
                  Just (Converter.Group v (kind /= 0) (q .&. 15 == 15) (q .&. 15 == 15))
      _ | s `elem` (FirstNorm :> SecondNorm :> Attended :> Nil) -> Just (Converter.Group v False (n .&. 31 == 31) (n .&. 255 == 255))
        | s == Activation -> Just (Converter.Group v False (n .&. 31 == 31) (n .&. 1023 == 1023))
        | otherwise -> Nothing) <$> stepNow <*> (Vector.results <$> vectorOut) <*> resultCount
  (small, scales) = converter converterInput
  smallCount = within (isJust <$> small) :: Signal dom (Unsigned 13)
  scaleCount = within (isJust <$> scales) :: Signal dom (Unsigned 8)

  -- INT8 values for the engine: 16 groups make a half block.
  vectorLength = (\s -> if s == Activation then 1024 else 256) <$> stepNow :: Signal dom (Unsigned 13)
  toEngine = (/= Rotating) <$> stepNow
  packer = register (repeat (repeat 0)) ((\v n old -> maybe old (\x -> replace (truncateB n :: Unsigned 4) x old) v) <$> small <*> smallCount <*> packer)
             :: Signal dom (Vec 16 (Vec 4 (Signed 8)))
  convertedVector = (\e v n len p -> if not e then Nothing else v >>= \x ->
      let w = n `mod` len in if truncateB w /= (15 :: Unsigned 4) then Nothing
      else Just (truncateB (n `div` len), lsb (w `shiftR` 4), truncateB (w `shiftR` 5), concat (init p :< x)))
    <$> toEngine <*> small <*> smallCount <*> vectorLength <*> packer
  blocksOf len = len `shiftR` 5
  mantissaWrite = (\e s n len -> if not e then Nothing else (\x -> (truncateB (n `div` resize (blocksOf len)), resize (n `mod` resize (blocksOf len)), Converter.mantissa x)) <$> s)
                  <$> toEngine <*> scales <*> scaleCount <*> vectorLength :: Signal dom (Maybe (Unsigned 2, Unsigned 5, Unsigned 16))
  powerWrite = (\e s -> if e then (\x -> if Converter.final x then Just ((), Converter.power x) else Nothing) =<< s else Nothing) <$> toEngine <*> scales
  powerLane = (\n len -> truncateB (n `div` resize (blocksOf len))) <$> scaleCount <*> vectorLength :: Signal dom (Unsigned 2)

  -- Q, K and V to DRAM. Rotated heads come in pairs: elements 2j, 2j + 32, 2j + 1, 2j + 33.
  headBytes = register (repeat 0) (fst <$> headPacked)
  headPacked = (\v n old -> case v of
      Nothing -> (old, Nothing)
      Just x ->
        let q = n `mod` 768
            j = resize (q .&. 15) :: Unsigned 6
            places = if q < 512 then 2 * j :> 2 * j + 32 :> 2 * j + 1 :> 2 * j + 33 :> Nil else map (4 * j +) (0 :> 1 :> 2 :> 3 :> Nil)
            new = foldl (\acc (p, y) -> replace p y acc) old (zip places x)
        in (new, if j == 15 then Just (truncateB (n `div` 768) :: Unsigned 2, truncateB (q `shiftR` 4) :: Unsigned 6, new) else Nothing))
    <$> (mux toEngine (pure Nothing) small) <*> smallCount <*> headBytes
  headWrite = (\h st g -> h >>= \(l, hq, bs) ->
      let pt = resize (patchOf g l) :: Address
          kind = hq `shiftR` 4
          hd = resize (hq .&. 15) :: Address
          address = case kind of
            0 -> queriesAt st + 17 * pt + hd
            1 -> keysAt st + hd * resize (patches st) + pt
            _ -> valuesAt st + hd * resize (patches st) + pt
      in Just (Write address maxBound (pack (reverse bs))))
    <$> (snd <$> headPacked) <*> setting <*> groupNow
  -- Scales: the 16 of Q in one beat per patch; those of K and V one by one, 16 bits each.
  queryBuffer = register (repeat 0) ((\s n old -> case s of
      Just x | n `mod` 48 < 16 -> replace (truncateB (n `mod` 48) :: Unsigned 4) (resize (pack (Converter.power x)) `shiftL` 16 .|. resize (pack (Converter.mantissa x))) old
      _ -> old) <$> mux toEngine (pure Nothing) scales <*> scaleCount <*> queryBuffer) :: Signal dom (Vec 16 (BitVector 32))
  scaleWrite = (\e s n st g qb -> if e then Nothing else s >>= \x ->
      let l = truncateB (n `div` 48) :: Unsigned 2
          hq = n `mod` 48
          pt = resize (patchOf g l) :: Address
          hd = resize (hq .&. 15) :: Address
          small16 = (truncateB (pack (Converter.power x)) :: BitVector 5) ++# (truncateB (pack (Converter.mantissa x)) :: BitVector 11)
          entryPlace = truncateB (patchOf g l) :: Unsigned 5
          mask = (3 :: BitVector 64) `shiftL` (2 * fromIntegral entryPlace)
          placeIn r = r + hd * scaleBeats st + (pt `shiftR` 5)
      in if hq < 16 then (if hq == 15 then Just (Write (queriesAt st + 17 * pt + 16) maxBound
                                                (pack (reverse (replace (15 :: Index 16) (resize (pack (Converter.power x)) `shiftL` 16 .|. resize (pack (Converter.mantissa x))) qb)))) else Nothing)
         else Just (Write (placeIn (if hq < 32 then keyScalesAt st else valueScalesAt st)) mask (pack (repeat small16 :: Vec 32 (BitVector 16)))))
    <$> toEngine <*> scales <*> scaleCount <*> setting <*> groupNow <*> queryBuffer

  -- x after the layer, four groups to a beat, and its mean.
  hiddenBeats = register (repeat (repeat 0)) ((\r n old -> maybe old (\(v, _) -> replace (truncateB n :: Unsigned 2) v old) r) <$> finalResults <*> resultCount <*> hiddenBeats)
  finalResults = (\s r -> if s == Final then r else Nothing) <$> stepNow <*> (Vector.results <$> vectorOut)
  hiddenWrite = (\r n b st g -> r >>= \(v, _) -> if truncateB n /= (3 :: Unsigned 2) then Nothing else
      let pt = resize (patchOf g (truncateB (n `shiftR` 8))) :: Address
      in Just (Write (hiddenAt st + 65 * pt + resize ((n .&. 255) `shiftR` 2)) maxBound (pack (reverse (concat (init b :< v))))))
    <$> finalResults <*> resultCount <*> hiddenBeats <*> setting <*> groupNow
  meanWrite = (\s m n st g -> if s /= Final then Nothing else m >>= \x ->
      let pt = resize (patchOf g (truncateB n)) :: Address
      in Just (Write (hiddenAt st + 65 * pt + 64) maxBound (resize (pack x))))
    <$> stepNow <*> (Vector.mean <$> vectorOut) <*> meanCount <*> setting <*> groupNow

  -- ---------------------------------------------------------------------------------------------------------------------
  -- Writes wait in a queue. Two can arise in one cycle: the second waits one cycle in a register.

  firstWrite = (\a b -> (a <|> b)) <$> headWrite <*> hiddenWrite
  secondWrite = (\a b -> (a <|> b)) <$> scaleWrite <*> meanWrite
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
  writesDone = (\q w -> q == 0 && not (isJust w)) <$> queued <*> waitingWrite

  -- ---------------------------------------------------------------------------------------------------------------------
  -- When a step is finished

  finishedNow = (\s received spare rows heads' sc vc rc mc wd vis -> case s of
      Idle -> False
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
      Flush -> wd && vis)
    <$> stepNow <*> allReceived <*> splitterFree <*> rowCounter <*> (not . isJust <$> waitingWrite) <*> scaleCount <*> smallCount
        <*> resultCount <*> meanCount <*> writesDone <*> written memory

data Route
  = RouteNowhere
  | RouteExponents
  | RouteSplit Destination (Unsigned 10)
  | RouteMean
  | RouteQuery
  | RouteQueryScales
  | RouteEngine
  | RouteKeyScales
  | RouteValueScales
  | RouteHead
  deriving (Generic, NFDataX, Show, Eq)
