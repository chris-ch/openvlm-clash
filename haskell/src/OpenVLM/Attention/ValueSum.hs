-- | The weighted sum of V vectors for four queries, 64 elements per cycle, divided by the sum of the weights.
--
-- Every multiplier keeps four sums in a ring that moves on with every beat. For heads of 256 they belong to the four quarters
-- of a vector. For heads of 64 they are four partial sums, which are added up while they are read.
module OpenVLM.Attention.ValueSum
  ( ValueBeat(..), valueSum
  ) where

import Clash.Annotations.SynthesisAttributes (Attr(StringAttr), annotate)
import Clash.Prelude
import Data.Maybe (isJust)
import OpenVLM.Arithmetic (delayLine, divider, flagDelay, roundingShifter, saturated, sliceProduct, wideProduct)
import OpenVLM.Attention.Scores (HeadSize(..), KeyScale(..), noScale)

-- | 64 elements of V. The beats of a longer vector follow each other, with the same scale and exponentials.
data ValueBeat = ValueBeat
  { exponentials :: Vec 4 (Unsigned 18)   -- ^ U1.17, one for each query
  , scale        :: KeyScale
  , elements     :: BitVector 512         -- ^ INT8, element 0 in the lowest bits
  } deriving (Generic, NFDataX, Show, Eq)

data State
  = Adding
  | Settling (Index 16)
  | Dividing (Index 4)
  | Reading (Unsigned 8)     -- ^ quarter and element
  | Finishing (Index 12)
  deriving (Generic, NFDataX, Show, Eq)

-- | The number of beats must be a multiple of four. The size must not change while a sum is in progress.
{-# OPAQUE valueSum #-}
valueSum
  :: forall dom. HiddenClockResetEnable dom
  => Signal dom HeadSize
  -> Signal dom (Maybe ValueBeat)
  -> ( Signal dom Bool                                              -- ^ ready: input is ignored otherwise
     , Signal dom (Maybe (Unsigned 8, Vec 4 (Signed 32))) )         -- ^ element by element, S16.16
valueSum size input = (ready, output)
 where
  pipe :: NFDataX a => a -> Signal dom a -> Signal dom a
  pipe = delay

  ready = (== Adding) <$> state
  beat0 = mux ready input (pure Nothing)
  valid0 = isJust <$> beat0
  isShort = (== Elements64) <$> size

  -- Which quarter of the vector the beat is; always the last one for short heads.
  quarter = register 0 ((\v q s -> if v && not s then q + 1 else q) <$> valid0 <*> quarter <*> isShort) :: Signal dom (Unsigned 2)
  complete0 = (\b q s -> maybe False (newest . scale) b && (s || q == maxBound)) <$> beat0 <*> quarter <*> isShort
  counts0 = (\v q -> v && q == 0) <$> valid0 <*> quarter
  -- The first four beats start the four sums.
  started = register 0 ((\v c n -> if c then 0 else if v then satSucc SatBound n else n) <$> valid0 <*> complete0 <*> started) :: Signal dom (Index 5)

  -- Without a beat everything is 0, so that the ring can move without changing the sums.
  field :: NFDataX a => a -> (ValueBeat -> a) -> Signal dom a
  field emptyData f = pipe emptyData (maybe emptyData f <$> beat0)
  exponentials1 = field (repeat 0) exponentials
  scale1 = field noScale scale

  -- Weight of the position, U9.17.
  weights8 :: Vec 4 (Signal dom (Signed 27))
  weights8 = map weight (unbundle exponentials1)
  weight e = roundingShifter (resize <$> product5 :: Signal dom (Signed 33)) amount5
   where product5 = (pipe 0 . pipe 0 . pipe 0) (mul <$> pipe 0 (positive <$> e) <*> pipe 0 (positive . mantissa <$> scale1))
  positive :: (KnownNat n, KnownNat (1 + n)) => Unsigned n -> Signed (1 + n)
  positive x = bitCoerce (0 :: Bit, x)
  amount5 = delayLine d4 0 ((\s -> fromIntegral (16 + extend (power s) :: Signed 8)) <$> scale1) :: Signal dom (Unsigned 6)
  values8 :: Signal dom (Vec 64 (Signed 8))
  values8 = reverse . unpack <$> delayLine d7 0 (field 0 elements)

  -- One register, copied by Vivado: it moves the rings of 256 multipliers.
  moves10 = annotate (StringAttr "max_fanout" "64" :> Nil)
              (register False ((||) <$> flagDelay d9 valid0 <*> ((\case { Reading i -> truncateB i == (62 :: Unsigned 6); _ -> False }) <$> state)))
  starts10 = flagDelay d10 ((\v n -> v && n < 4) <$> valid0 <*> started)
  oldestSums :: Vec 4 (Vec 64 (Signal dom (Signed 48)))
  -- A weight goes to 64 multipliers: Vivado copies its register, one copy for every 16, so that no wire crosses the chip.
  oldestSums = map (\w -> map (ring (annotate (StringAttr "max_fanout" "16" :> Nil) (pipe 0 w))) (unbundle (pipe (repeat 0) values8))) weights8
  ring w v = third
   where
    term10 = pipe 0 (mul <$> w <*> v) :: Signal dom (Signed 35)
    newestSum = delayEn 0 moves10 ((\new t old -> resize t + (if new then 0 else old)) <$> starts10 <*> term10 <*> third)
    first = delayEn 0 moves10 newestSum
    second = delayEn 0 moves10 first
    third = delayEn 0 moves10 second

  -- Sum of the exponentials.
  divisors :: Vec 4 (Signal dom (Unsigned 31))
  divisors = map total (unbundle exponentials1)
   where
    total e = s
     where s = pipe 0 ((\enable new x old -> if enable then extend x + (if new then 0 else old) else old)
                       <$> flagDelay d1 counts0 <*> (oldest <$> scale1) <*> e <*> s)

  state :: Signal dom State
  state = register Adding (next <$> state <*> complete0 <*> quotient)
  next s c divided = case s of
    Adding | c         -> Settling 0
           | otherwise -> Adding
    Settling i | i == maxBound -> Dividing 0
               | otherwise     -> Settling (i + 1)
    Dividing i | isJust divided -> if i == maxBound then Reading 0 else Dividing (i + 1)
               | otherwise      -> s
    Reading i | i == maxBound -> Finishing 0
              | otherwise     -> Reading (i + 1)
    Finishing i | i == maxBound -> Adding
                | otherwise     -> Finishing (i + 1)

  -- Each divisor in 18 bits. It is at least 2^17, so the shift is never negative.
  shifts = map (pipe 0 . fmap (\d -> fromIntegral (13 - countLeadingZeros d))) divisors :: Vec 4 (Signal dom (Unsigned 6))
  normal = zipWith (\d n -> roundingShifter ((\x -> resize (positive x)) <$> pipe 0 d :: Signal dom (Signed 34)) n) divisors shifts :: Vec 4 (Signal dom (Signed 20))
  entering = (/=) <$> state <*> pipe Adding state
  quotient = divider ((\s e n -> case s of
    Dividing i | e -> Just (1 `shiftL` 35, fromIntegral (n !! i))
    _ -> Nothing) <$> state <*> entering <*> pipe (repeat 1) (bundle normal))
  reciprocals :: Signal dom (Vec 4 (Signed 20))
  reciprocals = pipe (repeat 0) ((\s q old -> case (s, q) of { (Dividing i, Just v) -> replace i (positive v) old; _ -> old }) <$> state <*> quotient <*> reciprocals)

  -- Reading: 2 cycles to pick the element, 2 to add up the partial sums of short heads, 3 to shift, 5 to multiply, 1 to round.
  reading0 = (\case { Reading i -> Just i; _ -> Nothing }) <$> state
  place0 = (\case { Reading i -> i; _ -> 0 }) <$> state
  place2 = delayLine d2 0 place0
  place4 = delayLine d2 0 place2
  element i = truncateB i :: Unsigned 6
  part i = truncateB (i `shiftR` 6) :: Unsigned 2
  leaving4 = (\s r -> case r of
    Just i | not s     -> Just i
           | part i == 3 -> Just (extend (element i))
    _ -> Nothing) <$> isShort <*> foldl (\s _ -> register Nothing s) reading0 (repeat () :: Vec 4 ())
  output = (\i v -> (, v) <$> i) <$> foldl (\s _ -> register Nothing s) leaving4 (repeat () :: Vec 9 ())
                                 <*> bundle (zipWith3 result oldestSums shifts (unbundle reciprocals))
  result cells n r = pipe 0 (roundedResult <$> scaled12)
   where
    eights1 = pipe (repeat 0) ((\i v -> map (!! (truncateB i :: Unsigned 3)) (unconcat d8 v)) <$> place0 <*> bundle cells) :: Signal dom (Vec 8 (Signed 48))
    picked2 = pipe 0 ((\i v -> v !! (truncateB (i `shiftR` 3) :: Unsigned 3)) <$> pipe 0 place0 <*> eights1)
    partial3 = pipe 0 (asyncRam d64 (element <$> place2) (Just <$> bundle (element <$> place4, total4)))
    total4 = pipe 0 ((\s i a b -> if s && part i /= 0 then a + b else a) <$> isShort <*> pipe 0 place2 <*> pipe 0 picked2 <*> partial3) :: Signal dom (Signed 48)
    shifted7 = roundingShifter (resize <$> total4 :: Signal dom (Signed 50)) n :: Signal dom (Signed 36)
    -- Three DSP slices, as in openllm-clash: the lowest 17 bits, and two for the other 19.
    scaled12 = pipe 0 ((\h l -> (resize h `shiftL` 17) + resize l)
                       <$> (wideProduct 0 ((\v -> unpack (slice d35 d17 v)) <$> shifted7 :: Signal dom (Signed 19)) r :: Signal dom (Signed 39))
                       <*> pipe 0 (sliceProduct 2 ((\v -> unpack (0 ++# slice d16 d0 v)) <$> shifted7 :: Signal dom (Signed 18)) r))
                 :: Signal dom (Signed 56)
    roundedResult v = saturated ((resize v + (1 `shiftL` 18) :: Signed 58) `shiftR` 19)
