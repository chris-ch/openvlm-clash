-- | New exponent of a row, and the factors for its old values and for the change.
module OpenVLM.State.Rows
  ( RowFactors(..), rowFactors, rowLatency
  ) where

import Clash.Prelude
import OpenLLM.Arithmetic (delayLine)
import OpenVLM.State.Combiner (Change(..))
import OpenVLM.State.Format

data RowFactors = RowFactors
  { newPower   :: Exponent
  , keepFactor :: Signed 27   -- ^ 22 fraction bits
  , addFactor  :: Signed 27
  } deriving (Generic, NFDataX, Show, Eq)

rowLatency :: SNat 12
rowLatency = SNat

-- | One row per cycle. The exponent comes from an upper bound: the largest old value times the decay, plus the element of K
-- times the largest change. So the new values fit without looking at them first.
{-# OPAQUE rowFactors #-}
rowFactors
  :: forall dom. HiddenClockResetEnable dom
  => Signal dom Bool            -- ^ false: leave the row as it is
  -> Signal dom (Unsigned 18)   -- ^ decay, U1.17
  -> Signal dom Change
  -> Signal dom RowScale
  -> Signal dom (Signed 8)      -- ^ the element of K
  -> Signal dom RowFactors
rowFactors updating decays change scale key = pipe (RowFactors 0 0 0) (result <$> updating <*> delayLine d11 0 powers <*> delayLine d3 0 next <*> keeps <*> adds)
 where
  pipe :: NFDataX a => a -> Signal dom a -> Signal dom a
  pipe = delay

  powers = power <$> scale
  size = pipe 0 ((\k -> bitCoerce (if k < 0 then negate k else k)) <$> key) :: Signal dom (Unsigned 8)
  decay' = pipe 0 decays

  -- Cycles 1 to 3: bring both parts to the coarser of their units.
  oldUnit = pipe 0 ((\RowScale{power, extent} -> resize power + 17 - fromIntegral extent) <$> scale) :: Signal dom (Signed 10)
  newUnit = pipe 0 ((\(Change e n) -> e - fromIntegral n + 10) <$> change) :: Signal dom (Signed 10)
  unit = pipe 0 (min <$> oldUnit <*> newUnit)
  oldShift = pipe 0 (distance <$> oldUnit <*> newUnit)
  newShift = pipe 0 (distance <$> newUnit <*> oldUnit)
  distance a b = if a <= b then 0 else if a - b > 31 then 31 else fromIntegral (a - b) :: Unsigned 5
  oldPart = pipe 0 ((\d n -> d `shiftR` fromIntegral n) <$> decay' <*> oldShift) :: Signal dom (Unsigned 18)
  newPart = pipe 0 ((\k n -> (extend k `shiftL` 10) `shiftR` fromIntegral n) <$> pipe 0 size <*> newShift) :: Signal dom (Unsigned 18)

  -- Cycles 4 to 6: a little more than their sum, and its length.
  sum' = pipe 0 ((\a b -> extend a + extend b + 2) <$> oldPart <*> newPart) :: Signal dom (Unsigned 20)
  bound = pipe 0 ((\s -> s + (s `shiftR` 13) + 1) <$> sum')
  boundLength = pipe 0 (lengthOf . pack <$> bound)

  -- Cycles 7 and 8: the exponent grows by 3 at most.
  candidate = pipe 0 ((\n u -> 15 - fromIntegral n + u) <$> boundLength <*> delayLine d4 0 unit) :: Signal dom (Signed 10)
  highest = pipe 0 ((\e -> min 47 (resize e + 3)) <$> delayLine d6 0 powers) :: Signal dom (Signed 10)
  next = (truncateB <$> pipe 0 ((\c h -> max (-40) (min c h)) <$> candidate <*> highest)) :: Signal dom Exponent

  -- Cycles 9 to 11: the factors.
  keepShift = pipe 0 ((\old new -> clipped (resize old - resize new + 3)) <$> delayLine d8 0 powers <*> next)
  addShift = pipe 0 ((\(Change e _) new -> clipped (e - resize new - 22 + 26)) <$> change <*> next)
  clipped :: Signed 10 -> Unsigned 6
  clipped n | n < 0     = 0
            | n > 63    = 63
            | otherwise = fromIntegral n
  keeps = truncateB <$> lowered (bitCoerce . (0 :: Unsigned 2, , 0 :: Unsigned 8) <$> decay') keepShift :: Signal dom (Signed 27)
  adds = truncateB <$> lowered ((\k -> resize k `shiftL` 26 :: Signed 34) <$> delayLine d9 0 key) addShift :: Signal dom (Signed 27)

  result on old new k a
    | on        = RowFactors new k a
    | otherwise = RowFactors old (1 `shiftL` 22) 0
