-- | The element-wise work of both stages of the model on S16.16 values, four per cycle: LayerNorm and RMSNorm, four functions
-- (GELU, SiLU, sigmoid, softplus), a function of one vector times another, the rotation of Q and K, and the residual addition.
-- The arithmetic is in doc/encoder.md and doc/language.md, and in python/encoder.py and python/language.py bit for bit.
--
-- The vector unit of openllm-clash does the norms, the rotation and the addition. In front of it the mean is subtracted;
-- behind it the bias is added. The functions have their own way.
module OpenVLM.Vision.VectorUnit
  ( Operation(..), Function(..), Size(..), Group(..), Outputs(..), ResultCycles, vectorUnit, encoderVectorUnitTop
  ) where

import Clash.Prelude
import Data.Maybe (fromMaybe, isJust)
import OpenVLM.Arithmetic (delayLine, flagDelay, saturated, wideProduct)
import OpenVLM.VectorUnit (Size(..))
import qualified OpenVLM.VectorUnit as Library
import OpenVLM.Vision.Curves (CurveCycles, Function(..), curve)

data Operation
  = Measurement Size  -- ^ first pass of a norm: no output. The size the unit is told; the weights of the norm make up for the difference
  | Normalisation     -- ^ second pass of a norm: 'other' is the weight, S12.20
  | Curve Function    -- ^ the function of the values
  | Gated Function    -- ^ the function of the values, times 'other', in S16.16
  | Rotation          -- ^ values: a, b, a', b' with b = a + 32; 'other': cos, sin, cos', sin' in S2.14
  | Addition        -- ^ values + 'other'
  deriving (Generic, NFDataX, Show, Eq)

data Group = Group
  { operation :: Operation
  , values    :: Vec 4 (Signed 32)
  , other     :: Vec 4 (Signed 32)
  , offsets   :: Vec 4 (Signed 32)   -- ^ bias of the LayerNorm, for 'Normalisation'
  , centre    :: Signed 32           -- ^ mean of the vector, for both passes of LayerNorm
  , final     :: Bool                -- ^ last group of a vector; 'Measurement' and 'Addition' need it, others pass it on
  } deriving (Generic, NFDataX, Show, Eq)

data Outputs = Outputs
  { ready   :: Bool                                -- ^ no measurement in progress, so 'Normalisation' may begin
  , results :: Maybe (Vec 4 (Signed 32), Bool)     -- ^ in the order of the inputs, and whether they are the last of a vector
  , mean    :: Maybe (Signed 32)                   -- ^ of the 1,024 sums of an 'Addition', 4 cycles after the last of them
  } deriving (Generic, NFDataX, Show, Eq)

-- | From an input to its results.
type ResultCycles = 23

-- | One group per cycle, of any operation. A 'Normalisation' uses the last measured vector: wait until the unit is ready for
-- it. The next vector may be measured as soon as the last 'Normalisation' group is in.
{-# OPAQUE vectorUnit #-}
vectorUnit
  :: forall dom. HiddenClockResetEnable dom
  => Signal dom (Maybe Group)
  -> Signal dom Outputs
vectorUnit input = Outputs <$> ready' <*> results' <*> mean'
 where
  pipe :: NFDataX a => a -> Signal dom a -> Signal dom a
  pipe = delay

  -- A number at the end of a name is the cycle after the input.
  valid0 = isJust <$> input
  group0 = fromMaybe (Group Addition (repeat 0) (repeat 0) (repeat 0) 0 False) <$> input

  -- In front: values minus mean. GELU has its own way.
  difference1 = pipe (repeat 0) ((\g -> let m = if isNorm (operation g) then centre g else 0 in map (`sub` m) (values g)) <$> group0) :: Signal dom (Vec 4 (Signed 33))
  isNorm = \case { Measurement _ -> True; Normalisation -> True; _ -> False }
  group1 = pipe (Library.Group Library.Addition (repeat 0) (repeat 0) False)
                ((\g -> Library.Group (translated (operation g)) (repeat 0) (other g) (final g)) <$> group0)
  translated = \case
    Measurement n -> Library.Measurement n
    Normalisation -> Library.Normalisation
    Rotation      -> Library.Rotation
    _             -> Library.Addition
  group2 = pipe (Library.Group Library.Addition (repeat 0) (repeat 0) False)
                ((\g d -> g { Library.values = map saturated d }) <$> group1 <*> difference1)
  (ready2, results20) = Library.vectorUnit ((\v g -> if v then Just g else Nothing) <$> flagDelay d2 valid0 <*> group2)

  -- The functions, and the products: the other value in two halves of 16 bits, each multiplied in two DSP slices of its own,
  -- split by hand ('wideProduct', 4 cycles), then added up in the next cycle.
  function0 = (\g -> case operation g of { Curve f -> f; Gated f -> f; _ -> Gelu }) <$> group0
  curves7 = traverse (curve function0) (sequenceA (values <$> group0)) :: Signal dom (Vec 4 (Signed 32))
  other7 = delayLine (SNat @CurveCycles) (repeat 0) (other <$> group0)
  low11 = bundle (zipWith (\c o -> wideProduct 0 c ((\v -> bitCoerce (0 :: Bit, truncateB (bitCoerce v :: Unsigned 32) :: Unsigned 16) :: Signed 17) <$> o))
                          (unbundle curves7) (unbundle other7)) :: Signal dom (Vec 4 (Signed 49))
  high11 = bundle (zipWith (\c o -> wideProduct 1 c ((\v -> truncateB (v `shiftR` 16) :: Signed 16) <$> o))
                           (unbundle curves7) (unbundle other7)) :: Signal dom (Vec 4 (Signed 48))
  sum12 = pipe (repeat 0) (zipWith (\h l -> (resize h `shiftL` 16) + resize l + 32768) <$> high11 <*> low11) :: Signal dom (Vec 4 (Signed 65))
  gated13 = pipe (repeat 0) (map (\x -> saturated (x `shiftR` 16)) <$> sum12) :: Signal dom (Vec 4 (Signed 32))
  curves20 = delayLine (SNat @(20 - CurveCycles)) (repeat 0) curves7
  gated20 = delayLine d7 (repeat 0) gated13
  own20 = delayLine d20 Nothing ((\g -> case operation g of { Curve _ -> Just False; Gated _ -> Just True; _ -> Nothing }) <$> group0)
  -- Behind: plus bias. All other operations add 0.
  result21 = pipe (repeat 0) ((\own c p r -> case own of { Just False -> c; Just True -> p; Nothing -> maybe (repeat 0) fst r })
                              <$> own20 <*> curves20 <*> gated20 <*> results20)
  offsets21 = delayLine d21 (repeat 0) ((\g -> if operation g == Normalisation then offsets g else repeat 0) <$> group0)
  sum22 = pipe (repeat 0) (zipWith add <$> result21 <*> offsets21) :: Signal dom (Vec 4 (Signed 33))
  result23 = pipe (repeat 0) (map saturated <$> sum22) :: Signal dom (Vec 4 (Signed 32))
  valid23 = flagDelay (SNat @ResultCycles) ((\v g -> v && not (measuring (operation g))) <$> valid0 <*> group0)
  measuring = \case { Measurement _ -> True; _ -> False }
  final23 = delayLine (SNat @ResultCycles) False (final <$> group0)
  results' = (\v x l -> if v then Just (x, l) else Nothing) <$> valid23 <*> result23 <*> final23

  -- The library sees a measurement two cycles late.
  measures = maybe False (measuring . operation) <$> input
  ready' = (\r a b -> r && not a && not b) <$> ready2 <*> flagDelay d1 measures <*> flagDelay d2 measures

  -- The mean of a vector, while it is written.
  adds23 = flagDelay (SNat @ResultCycles) (maybe False ((== Addition) . operation) <$> input)
  pairs24 = pipe (repeat 0) (map (\p -> add (head p) (last p)) . unconcat d2 <$> result23) :: Signal dom (Vec 2 (Signed 33))
  four25 = pipe 0 ((\p -> add (head p) (last p)) <$> pairs24) :: Signal dom (Signed 34)
  adds25 = flagDelay d2 adds23
  final25 = delayLine d2 False final23
  first25 = register True ((\enable l old -> if enable then l else old) <$> adds25 <*> final25 <*> first25)
  total26 = pipe 0 ((\enable new x old -> if enable then resize x + (if new then 512 else old) else old)
                    <$> adds25 <*> first25 <*> four25 <*> total26) :: Signal dom (Signed 43)
  mean' = register Nothing ((\done t -> if done then Just (truncateB (t `shiftR` 10)) else Nothing)
                            <$> flagDelay d1 ((&&) <$> adds25 <*> final25) <*> total26)

{-# ANN encoderVectorUnitTop
  (Synthesize
    { t_name   = "encoder_vector_unit"
    , t_inputs = [ PortName "clk", PortName "rst", PortName "en", PortName "group" ]
    , t_output = PortName "outputs"
    }) #-}
{-# OPAQUE encoderVectorUnitTop #-}
-- | Registers around the unit, so that its ports do not limit the clock.
encoderVectorUnitTop
  :: Clock System -> Reset System -> Enable System
  -> Signal System (Maybe Group)
  -> Signal System Outputs
encoderVectorUnitTop = exposeClockResetEnable $ \input -> register (Outputs True Nothing Nothing) (vectorUnit (register Nothing input))
