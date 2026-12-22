-- | The gates of linear attention, and the factors that the state unit takes for each head and position:
--
-- > decay = exp(-rate * speed)                    speed = softplus(a + bias), from the vector unit
-- > a     = scale of V * beta / |k|               beta = sigmoid(b), from the vector unit
-- > b     = decay * beta / |k|^2
-- > n     = 2^8 / (|q| * sqrt 128)                for the 8 more fraction bits behind the state unit
--
-- |q| and |k| come from the sums of the squares of the conversion, by a table of the reciprocal square root. Products of
-- mantissas are rounded back to 17 bits after each multiplication. The arithmetic is in doc/language.md, and in
-- python/language.py bit for bit.
module OpenVLM.Language.Gates
  ( Head(..), gates, GatesCycles, gatesTop
  ) where

import Clash.Prelude
import Data.Maybe (fromMaybe, isJust)
import OpenLLM.Arithmetic (delayLine, flagDelay)
import OpenLLM.Exponential (exponential)
import OpenVLM.State.Format (Factor(..), TokenScales(..))
import qualified Prelude as P

-- | One head at one position.
data Head = Head
  { beta         :: Unsigned 17                 -- ^ U1.16, at most 1
  , speed        :: Unsigned 31                 -- ^ S16.16, never negative
  , rate         :: (Unsigned 17, Unsigned 5)   -- ^ mantissa / 2^exponent, a constant of the head; exponents are 9 to 22
  , valueScale   :: (Unsigned 16, Signed 6)     -- ^ of V, from the conversion: mantissa / 2^(power + 16)
  , querySquares :: Unsigned 22                 -- ^ of the INT8 values, from the conversion
  , keySquares   :: Unsigned 22
  } deriving (Generic, NFDataX, Show, Eq)

-- | From a head to its factors.
type GatesCycles = 30

-- | The exponent of a factor that is zero.
far :: Signed 9
far = 100

-- | One head per cycle.
{-# OPAQUE gates #-}
gates :: forall dom. HiddenClockResetEnable dom => Signal dom (Maybe Head) -> Signal dom (Maybe TokenScales)
gates input = (\v s -> if v then Just s else Nothing) <$> flagDelay (SNat @GatesCycles) (isJust <$> input) <*> scales30
 where
  pipe :: NFDataX a => a -> Signal dom a -> Signal dom a
  pipe = delay

  -- A number at the end of a name is the cycle after the input.
  head0 = fromMaybe (Head 0 0 (0, 0) (0, 0) 0 0) <$> input
  beta0 = beta <$> head0

  -- 1 cycle into the multiplier, 2 for the product. The largest is speed times rate, 48 bits.
  times :: (KnownNat a, KnownNat b) => Signal dom (Unsigned a) -> Signal dom (Unsigned b) -> Signal dom (Unsigned 48)
  times x y = pipe 0 (pipe 0 ((\a b -> resize a * resize b) <$> pipe 0 x <*> pipe 0 y))

  -- The decay: the distance rate * speed, rounded, then the exponential of the softmax, 13 cycles.
  distance4 = pipe 0 ((\p e -> clipped (shiftRounded p (extend e))) <$> times (speed <$> head0) (fst . rate <$> head0) <*> delayLine d3 0 (snd . rate <$> head0))
  clipped d = truncateB (min d 1048575) :: Unsigned 20   -- from 12.5 on the exponential is 0
  decay18 = pipe 0 (min 131072 <$> exponential distance4)

  -- 1 / |q| and 1 / |k|.
  query4 = reciprocalRoot (querySquares <$> head0)
  key4 = reciprocalRoot (keySquares <$> head0)

  -- a = scale of V * beta / |k|: the scale of V is mantissa / 2^(power + 16), beta has 16 fraction bits.
  scaled6 = normalising (times (fst . valueScale <$> head0) beta0) (delayLine d3 0 ((\(_, p) -> extend p + 32) . valueScale <$> head0))
  key6 = delayLine d2 (0, 0) key4
  a12 = normalising (times (mantissa <$> scaled6) (fst <$> key6)) (delayLine d3 0 ((\s (_, e) -> scaling s + e) <$> scaled6 <*> key6))

  -- 1 / |k|^2
  square10 = normalising (times (fst <$> key4) (fst <$> key4)) (delayLine d3 0 ((\(_, e) -> 2 * e) <$> key4))

  -- b = decay * beta / |k|^2: the decay has 17 fraction bits.
  gated24 = normalising (times decay18 (delayLine d18 0 beta0)) (pure 33)
  square24 = delayLine d14 (Factor 0 far) square10
  b30 = normalising (times (mantissa <$> gated24) (mantissa <$> square24)) (delayLine d3 0 ((\g s -> scaling g + scaling s) <$> gated24 <*> square24))

  -- n = 1 / (|q| sqrt 128), times 2^8: 46341 / 2^16 is 1 / sqrt 2.
  n8 = pipe (Factor 0 far) ((\p (_, e) -> let m = truncateB (shiftRounded p 16) :: Unsigned 17
                                          in if m == 0 then Factor 0 far else Factor m (e + 3 - 8))
                            <$> times (fst <$> query4) (pure (46341 :: Unsigned 16)) <*> delayLine d3 (0, 0) query4)

  scales30 = TokenScales <$> delayLine d18 (Factor 0 far) a12 <*> b30 <*> delayLine d22 (Factor 0 far) n8 <*> delayLine d12 0 decay18

-- | x / 2^n, rounded half up.
shiftRounded :: Unsigned 48 -> Unsigned 6 -> Unsigned 48
shiftRounded x n = if n == 0 then x else truncateB ((extend x + (1 `shiftL` (fromIntegral n - 1)) :: Unsigned 49) `shiftR` fromIntegral n)

-- | A positive mantissa / 2^exponent as a factor of the state unit, the mantissa rounded to 17 bits. 3 cycles.
normalising :: forall dom. HiddenClockResetEnable dom => Signal dom (Unsigned 48) -> Signal dom (Signed 9) -> Signal dom Factor
normalising m e = delay (Factor 0 far) (final <$> rounded2)
 where
  dropped1 = delay (0, 0, 0) ((\x p -> (x, p, fromIntegral (max 0 (31 - countLeadingZeros x)) :: Unsigned 6)) <$> m <*> e)
  rounded2 = delay (0, 0) ((\(x, p, d) -> (truncateB (shiftRounded x d) :: Unsigned 18, p - fromIntegral d)) <$> dropped1)
  -- Rounding up can make 18 bits.
  final (x, p)
    | x == 0         = Factor 0 far
    | x >= 131072    = Factor (truncateB (x `shiftR` 1)) (p - 1)
    | otherwise      = Factor (truncateB x) p

-- | 1 / sqrt x as mantissa / 2^exponent with 17 bits, by a table over 1 to 2 and 2 to 4 with straight lines in between. 4 cycles.
reciprocalRoot :: forall dom. HiddenClockResetEnable dom => Signal dom (Unsigned 22) -> Signal dom (Unsigned 17, Signed 9)
reciprocalRoot x = delay (0, 0) ((\(start, rise) (zero, e) -> (if zero then 0 else truncateB (min 131071 (start - rise)), e)) <$> line3 <*> delayLine d2 (True, 0) given1)
 where
  -- x = f * 2^size; the leading one goes to bit 18.
  place v = (odd', index, rest, (v == 0, 17 + ((size - (if odd' == 1 then 1 else 0)) `shiftR` 1)))
   where
    size = 21 - fromIntegral (countLeadingZeros v) :: Signed 9
    odd' = lsb size
    top = if size <= 18 then v `shiftL` fromIntegral (18 - size) else v `shiftR` fromIntegral (size - 18)
    index = truncateB (top `shiftR` 10) :: Unsigned 8
    rest = truncateB top :: Unsigned 10
  placed1 = delay (0, 0, 0, (True, 0)) (place <$> x)
  given1 = (\(_, _, _, g) -> g) <$> placed1
  entry2 = rom rootTable ((\(o, i, _, _) -> bitCoerce (o, i) :: Unsigned 9) <$> placed1)
  line3 = delay (0, 0) ((\(start, difference) r -> (extend start :: Unsigned 19, truncateB (((extend difference * extend r :: Unsigned 21) + 512) `shiftR` 10) :: Unsigned 19))
                        <$> entry2 <*> delay 0 ((\(_, _, r, _) -> r) <$> placed1))

-- | 2^17 / sqrt f for f from 1 to 2, then from 2 to 4, in 256 steps each: the entry and the difference to the next one.
rootTable :: Vec 512 (Unsigned 18, Unsigned 10)
rootTable = $(
  let value :: Int -> Int -> Integer
      value o i = P.floor (2 ** 17 / P.sqrt ((if o == 0 then 1 else 2) * (1 + P.fromIntegral i / 256)) + 0.5 :: Double)
  in listToVecTH [ (P.fromInteger (value o i), P.fromInteger (value o i - value o (i + 1))) :: (Unsigned 18, Unsigned 10)
                 | o <- [0, 1 :: Int], i <- [0 .. 255] ])

-- | For measuring area and speed.
{-# ANN gatesTop
  (Synthesize
    { t_name   = "gates"
    , t_inputs = [ PortName "clk", PortName "rst", PortName "en", PortName "head" ]
    , t_output = PortName "scales"
    }) #-}
{-# OPAQUE gatesTop #-}
gatesTop :: Clock System -> Reset System -> Enable System -> Signal System (Maybe Head) -> Signal System (Maybe TokenScales)
gatesTop = exposeClockResetEnable $ \h -> register Nothing (gates (register Nothing h))
