-- | GELU in its approximate form with tanh, by a table of 512 steps from -8 to 8 with straight lines in between.
module OpenVLM.Encoder.Gelu
  ( gelu, GeluCycles
  ) where

import Clash.Prelude
import OpenLLM.Arithmetic (delayLine)
import qualified Prelude as P

-- | From an input to its result.
type GeluCycles = 7

-- | GELU(x) with 16 fraction bits, from -8 in steps of 1/32, and the difference to the next entry.
geluTable :: Vec 512 (Signed 20, Signed 13)
geluTable = $(
  let entry :: Int -> Integer
      entry i = let x = P.fromIntegral i / 32 - 8 :: Double
                in P.floor (x / 2 * (1 + P.tanh (P.sqrt (2 / P.pi) * (x + 0.044715 * x * x * x))) * 65536 + 0.5)
  in listToVecTH [ (P.fromInteger (entry i), P.fromInteger (entry (i + 1) - entry i)) :: (Signed 20, Signed 13)
                 | i <- [0 .. 511] ])

-- | S16.16 to S16.16, one value per cycle.
gelu :: forall dom. HiddenClockResetEnable dom => Signal dom (Signed 32) -> Signal dom (Signed 32)
gelu x = delay 0 (mux (delayLine d5 False (delay False (above <$> x))) (delayLine d6 0 x) (resize <$> curve))
 where
  above v = v >= 524288
  place = delay 0 ((\v -> if v < -524288 then 0 else truncateB (bitCoerce (v + 524288) :: Unsigned 32)) <$> x) :: Signal dom (Unsigned 20)
  -- One register behind the memory, two behind the multiplier.
  (start, slope) = unbundle (delay (0, 0) (rom geluTable ((\p -> truncateB (p `shiftR` 11) :: Unsigned 9) <$> place)))
  rest = delayLine d2 0 ((\p -> bitCoerce (0 :: Bit, truncateB p :: Unsigned 11)) <$> place) :: Signal dom (Signed 12)
  rise = delayLine d2 0 (mul <$> slope <*> rest) :: Signal dom (Signed 25)
  curve = delay 0 ((\y r -> resize y + resize ((r + 1024) `shiftR` 11)) <$> delayLine d2 0 start <*> rise) :: Signal dom (Signed 21)
