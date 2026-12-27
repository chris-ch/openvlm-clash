-- | Four functions of one value, by one table with straight lines in between, for both stages of the model:
--
-- > function   from      to     steps   beyond the end
-- > GELU       -8        8      1/32    x above, 0 below   (the approximate form with tanh, for the vision encoder)
-- > SiLU       -16       16     1/32    x above, 0 below
-- > sigmoid    -16       16     1/16    1 above, 0 below
-- > softplus   -16       16     1/16    x above, 0 below
--
-- 512 steps each, but 1,024 for SiLU, which the language decoder needs finer; 16 fraction bits. The arithmetic is in doc/encoder.md and doc/language.md, and in python/encoder.py and
-- python/language.py bit for bit.
module OpenVLM.Vision.Curves
  ( Function(..), curve, CurveCycles
  ) where

import Clash.Prelude
import OpenLLM.Arithmetic (delayLine)
import qualified Prelude as P

data Function = Gelu | Silu | Sigmoid | Softplus
  deriving (Generic, NFDataX, Show, Eq, Enum, Bounded)

-- | From an input to its result.
type CurveCycles = 7

-- | Each function from its start, with 16 fraction bits, and the difference to the next entry.
curveTable :: Vec 2560 (Signed 21, Signed 14)
curveTable = $(
  let value :: Int -> Int -> Integer
      value f i
        | f == 0 = let x = P.fromIntegral i / 32 - 8 :: Double
                   in P.floor (x / 2 * (1 + P.tanh (P.sqrt (2 / P.pi) * (x + 0.044715 * x * x * x))) * 65536 + 0.5)
        | otherwise =
            let x = P.fromIntegral i / (if f == 1 then 32 else 16) - 16 :: Double
                y = case f of
                  1 -> x / (1 + P.exp (-x))
                  2 -> 1 / (1 + P.exp (-x))
                  _ -> P.log (1 + P.exp x)
            in P.floor (y * 65536 + 0.5)
  in listToVecTH [ (P.fromInteger (value f i), P.fromInteger (value f (i + 1) - value f i)) :: (Signed 21, Signed 14)
                 | f <- [0 .. 3], i <- [0 .. (if f == 1 then 1023 else 511)] ])

-- | S16.16 to 16 fraction bits, one value per cycle.
curve :: forall dom. HiddenClockResetEnable dom => Signal dom Function -> Signal dom (Signed 32) -> Signal dom (Signed 32)
curve function x = delay 0 (mux (delayLine d5 False (delay False (above <$> function <*> x))) (delayLine d6 0 (beyond <$> function <*> x)) (resize <$> line))
 where
  limit f = if f == Gelu then 524288 else 1048576 :: Signed 32
  above f v = v >= limit f
  beyond f v = if f == Sigmoid then 65536 else v
  -- The place in the table: 21 bits from the start of the function. GELU and SiLU have steps of 1/32, so their rest gets one bit more.
  place = delay (0, 0) (address <$> function <*> x) :: Signal dom (Unsigned 12, Unsigned 12)
  address f v
    | f == Gelu = (resize (truncateB (p `shiftR` 11) :: Unsigned 9), fine)
    | f == Silu = (512 + resize (truncateB (p `shiftR` 11) :: Unsigned 10), fine)
    | otherwise = (base + resize (truncateB (p `shiftR` 12) :: Unsigned 9), resize (truncateB p :: Unsigned 12))
   where
    p = if v < negate (limit f) then 0 else truncateB (bitCoerce (v + limit f) :: Unsigned 32) :: Unsigned 21
    fine = (resize (truncateB p :: Unsigned 11) :: Unsigned 12) `shiftL` 1
    base = if f == Sigmoid then 1536 else 2048
  -- One register behind the memory, two behind the multiplier.
  (start, slope) = unbundle (delay (0, 0) (rom curveTable (fst <$> place)))
  rest = delayLine d2 0 ((\(_, r) -> bitCoerce (0 :: Bit, r)) <$> place) :: Signal dom (Signed 13)
  rise = delayLine d2 0 (mul <$> slope <*> rest) :: Signal dom (Signed 27)
  line = delay 0 ((\y r -> resize y + resize ((r + 2048) `shiftR` 12)) <$> delayLine d2 0 start <*> rise) :: Signal dom (Signed 22)
