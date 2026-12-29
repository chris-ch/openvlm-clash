-- | The element-wise work of both stages of the model on S16.16 values, four per cycle: LayerNorm and RMSNorm, four functions
-- (GELU, SiLU, sigmoid, softplus), a function of one vector times another, the rotation of Q and K, and the residual addition.
-- The arithmetic is in doc/encoder.md and doc/language.md, and in python/encoder.py and python/language.py bit for bit.
--
-- The norms, the rotation and the addition go through 'normsAndRotation', which came from openllm-clash (commit 425b9d6,
-- haskell/src/OpenLLM/VectorUnit.hs, MIT licence, Copyright (c) 2025-2026 Christophe Alexandre; without its SiLU, as the
-- functions have their own way here). In front of it the mean is subtracted; behind it the bias is added.
module OpenVLM.VectorUnit
  ( Operation(..), Function(..), Size(..), Group(..), Outputs(..), ResultCycles, vectorUnit, rootTable, vectorUnitTop
  ) where

import Clash.Prelude
import Data.Maybe (fromMaybe, isJust)
import OpenVLM.Arithmetic (delayLine, flagDelay, roundingShifter, saturated, wideProduct)
import OpenVLM.Vision.Curves (CurveCycles, Function(..), curve)
import qualified Prelude as P

-- | Number of elements of a vector to normalise.
data Size = Elements128 | Elements256 | Elements2048
  deriving (Generic, NFDataX, Show, Eq)

-- | 1/sqrt(m) in 17 fraction bits and the difference to the next entry: first for m from 1 to 2, then 2 to 4.
rootTable :: Vec 512 (Unsigned 18, Unsigned 9)
rootTable = $(
  let entry :: Double -> Int -> Integer
      entry from i = P.floor (2 P.** 17 / P.sqrt (from * (1 + P.fromIntegral i / 256)) + 0.5)
  in listToVecTH [ (P.fromInteger (entry f i), P.fromInteger (entry f i - entry f (i + 1))) :: (Unsigned 18, Unsigned 9)
                 | f <- [1, 2], i <- [0 .. 255] ])

data Operation
  = Measurement Size  -- ^ first pass of a norm: no output. Other sizes are told 2,048, and the weights take the factor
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
  group1 = pipe idle ((\g -> g { values = repeat 0, offsets = repeat 0, centre = 0 }) <$> group0)
  group2 = pipe idle ((\g d -> g { values = map saturated d }) <$> group1 <*> difference1)
  idle = Group Addition (repeat 0) (repeat 0) (repeat 0) 0 False
  (ready2, results20) = normsAndRotation ((\v g -> if v then Just g else Nothing) <$> flagDelay d2 valid0 <*> group2)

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

  -- The norms see a measurement two cycles late.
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

-- | RMSNorm, the rotation and the addition, from the vector unit of openllm-clash. Results come 18 cycles after the group.
--
-- Each lane has a 32 x 19 multiplier, followed by a 32 x 32 multiplier and an adder:
--
-- > operation      first result u      output
-- > Measurement                        round(x * x, 10), only added up
-- > Normalisation  x * 1/sqrt(mean)    round(u * other, 29)
-- > Rotation       partner * sin       round(x * cos -+ u, 14)
-- > Addition                           x + other
--
-- The functions go through it as additions; their results are not used.
normsAndRotation
  :: forall dom. HiddenClockResetEnable dom
  => Signal dom (Maybe Group)
  -> ( Signal dom Bool                                  -- ^ no measurement in progress
     , Signal dom (Maybe (Vec 4 (Signed 32), Bool)) )   -- ^ results, and whether they are the last of a vector
normsAndRotation input = (ready, output)
 where
  pipe :: NFDataX a => a -> Signal dom a -> Signal dom a
  pipe = delay

  -- A number at the end of a name is the cycle after the input.
  valid0 = isJust <$> input
  group1 = pipe (Group Addition (repeat 0) (repeat 0) (repeat 0) 0 False) (flip fromMaybe <$> input <*> group1)
  group9 = delayLine d8 (Group Addition (repeat 0) (repeat 0) (repeat 0) 0 False) group1
  op9 = operation <$> group9
  op10 = pipe Addition op9
  op14 = delayLine d4 Addition op10
  op16 = delayLine d2 Addition op14

  lanes :: Vec 4 (Signal dom (Signed 54))
  lanes = map lane (0 :> 1 :> 2 :> 3 :> Nil)

  lane :: Index 4 -> Signal dom (Signed 54)
  lane n = rounded17
   where
    odd' = testBit n 0
    partner = if odd' then n - 1 else n + 1
    cosine = if odd' then n - 1 else n
    sine = if odd' then n else n + 1

    -- First multiplier.
    wide1 = (\g -> values g !! (if operation g == Rotation then partner else n)) <$> group1
    small1 = (\g r -> if operation g == Rotation then truncateB (other g !! sine) else r) <$> group1 <*> root
    product6 = pipe 0 (wideProduct 0 wide1 small1) :: Signal dom (Signed 51)
    -- The shift can be down to -2, so it counts from there.
    unit9 = roundingShifter ((\p -> resize p `shiftL` 2) <$> product6 :: Signal dom (Signed 54)) amount :: Signal dom (Signed 32)

    -- Second multiplier.
    a9 = firstFactor <$> op9 <*> unit9 <*> ((!! n) . values <$> group9)
    firstFactor Normalisation u _ = u
    firstFactor _             _ x = x
    b9 = (\g -> case operation g of
      Measurement _ -> values g !! n
      Rotation      -> other g !! cosine
      Normalisation -> other g !! n
      _             -> 1) <$> group9 :: Signal dom (Signed 32)
    -- 32 x 32 bits: four DSP slices.
    product15 = pipe 0 (pipe 0 ((\h l -> (resize h `shiftL` 17) + resize l)
      <$> (wideProduct 1 a9 ((\v -> unpack (slice d31 d17 v)) <$> b9 :: Signal dom (Signed 15)) :: Signal dom (Signed 47))
      <*> (wideProduct 2 a9 ((\v -> unpack (0 ++# slice d16 d0 v)) <$> b9 :: Signal dom (Signed 18)) :: Signal dom (Signed 50)))) :: Signal dom (Signed 64)

    -- The second term, with half of the last digit for rounding.
    second15 = pipe 0 (term <$> op14 <*> delayLine d8 0 product6 <*> delayLine d5 0 ((!! n) . other <$> group9)) :: Signal dom (Signed 53)
    term op p o = case op of
      Measurement _ -> 512
      Normalisation -> 1 `shiftL` 28
      Rotation      -> (if odd' then resize p else negate (resize p)) + 8192
      _             -> resize o

    total16 = pipe 0 ((\p s -> resize p + resize s) <$> product15 <*> second15) :: Signal dom (Signed 66)
    rounded17 = pipe 0 ((\op t -> case op of
      Measurement _ -> resize (t `shiftR` 10)
      Normalisation -> resize (t `shiftR` 29)
      Rotation      -> resize (t `shiftR` 14)
      _             -> resize t) <$> op16 <*> total16)

  isMeasurement (Measurement _) = True
  isMeasurement _ = False

  measuring17 = (&&) <$> flagDelay d17 valid0 <*> pipe False (isMeasurement <$> op16)
  final17 = delayLine d8 False (final <$> group9)
  output = (\ok v l -> if ok then Just (v, l) else Nothing)
           <$> flagDelay d1 ((\v m -> v && not m) <$> flagDelay d17 valid0 <*> measuring17)
           <*> pipe (repeat 0) (map saturated <$> bundle lanes)
           <*> pipe False final17

  -- Sum of the squares, U42.22, starting from epsilon times the number of elements.
  pairs18 = pipe (repeat 0) (map pair . unconcat d2 <$> bundle lanes) :: Signal dom (Vec 2 (Unsigned 64))
  pair squares = extend (bitCoerce (sum squares) :: Unsigned 54)
  four19 = pipe 0 (sum <$> pairs18)
  measuring19 = flagDelay d2 measuring17
  last19 = flagDelay d2 ((&&) <$> measuring17 <*> final17)
  size19 = delayLine d3 Elements128 ((\case { Measurement s -> s; _ -> Elements128 }) <$> op16)
  first19 = register True ((\enable l old -> if enable then l else old) <$> measuring19 <*> last19 <*> first19)
  sum20 :: Signal dom (Unsigned 64)
  sum20 = pipe 0 ((\enable new size x old -> if not enable then old else x + (if new then epsilon size else old))
                  <$> measuring19 <*> first19 <*> size19 <*> four19 <*> sum20)
  epsilon Elements128 = 537
  epsilon Elements256 = 1074
  epsilon Elements2048 = 8590

  -- Its length gives the power of two, its leading bits the place in the table.
  -- Leading zeros are counted within each byte first, because counting over 64 bits takes too long.
  bytes21 = pipe (repeat (0, False)) (map (\b -> (truncateB (fromIntegral (countLeadingZeros b) :: Unsigned 4), b /= 0))
                                      . byteVector <$> sum20) :: Signal dom (Vec 8 (Unsigned 3, Bool))
  byteVector v = unpack (pack v) :: Vec 8 (BitVector 8)
  zeros22 = pipe 0 ((\bytes -> bitCoerce (foldr (\(i, (n, used)) rest -> if used then (i, n) else rest) (0 :: Unsigned 3, 0 :: Unsigned 3)
                                          (zip (iterateI (+ 1) 0) (bytes :: Vec 8 (Unsigned 3, Bool))))) <$> bytes21) :: Signal dom (Unsigned 6)
  coarse23 = pipe 0 ((\s z -> s `shiftL` fromIntegral (z .&. 56)) <$> delayLine d2 0 sum20 <*> zeros22)
  leading24 = pipe 0 ((\s z -> truncateB ((s `shiftL` fromIntegral (z .&. 7)) `shiftR` 45)) <$> coarse23 <*> pipe 0 zeros22) :: Signal dom (Unsigned 18)
  power23 = pipe 0 ((\z size -> 42 - bitCoerce (0 :: Bit, z) - logarithm size) <$> zeros22 <*> delayLine d3 Elements128 size19) :: Signal dom (Signed 7)
  logarithm = \case { Elements128 -> 7; Elements256 -> 8; Elements2048 -> 11 }
  power24 = pipe 0 power23
  entry26 = pipe (0, 0) (rom rootTable ((\p l -> bitCoerce (not (testBit p 0), truncateB (l `shiftR` 10) :: Unsigned 8) :: Unsigned 9) <$> power24 <*> leading24))
  rest26 = delayLine d2 0 ((\l -> truncateB l :: Unsigned 10) <$> leading24)
  step28 = pipe 0 ((\p -> truncateB ((p + 512) `shiftR` 10)) <$> pipe 0 (mul . snd <$> entry26 <*> rest26)) :: Signal dom (Unsigned 9)
  measured28 = flagDelay d9 last19
  root :: Signal dom (Signed 19)
  root = pipe 0 ((\enable (y, _) s old -> if enable then bitCoerce (0 :: Bit, y - resize s) else old)
                 <$> measured28 <*> delayLine d2 (0, 0) entry26 <*> step28 <*> root)
  -- 10 + (power - 2 + odd) / 2
  amount :: Signal dom (Unsigned 6)
  amount = pipe 0 ((\enable p old -> if enable then fromIntegral ((p + 19) `shiftR` 1) else old) <$> measured28 <*> delayLine d4 0 power24 <*> amount)

  ready = register True ((\g done old -> case g of { Just Group{operation = Measurement _} -> False; _ -> old || done })
                         <$> input <*> measured28 <*> ready)

{-# ANN vectorUnitTop
  (Synthesize
    { t_name   = "vector_unit"
    , t_inputs = [ PortName "clk", PortName "rst", PortName "en", PortName "group" ]
    , t_output = PortName "outputs"
    }) #-}
{-# OPAQUE vectorUnitTop #-}
-- | Registers around the unit, so that its ports do not limit the clock.
vectorUnitTop
  :: Clock System -> Reset System -> Enable System
  -> Signal System (Maybe Group)
  -> Signal System Outputs
vectorUnitTop = exposeClockResetEnable $ \input -> register (Outputs True Nothing Nothing) (vectorUnit (register Nothing input))
