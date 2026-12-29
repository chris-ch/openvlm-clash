-- | Attention scores of four queries: scales the sums of the engine, stores them, and turns them into exponentials once the
-- largest one of each query is known. One position per cycle.
module OpenVLM.Attention.Scores
  ( HeadSize(..), Position, QueryScale, KeyScale(..), noScale, ReadCycles, scores
  ) where

import Clash.Prelude
import Data.Maybe (isJust)
import OpenVLM.Arithmetic (delayLine, flagDelay, roundingShifter, wideProduct)
import OpenVLM.Exponential (exponential)

-- | Heads of 64 elements for the vision encoder, of 256 for the language decoder.
data HeadSize = Elements64 | Elements256
  deriving (Generic, NFDataX, Show, Eq)

type Position = Unsigned 13

-- | Mantissa and exponent of a query.
type QueryScale = (Unsigned 16, Signed 6)

-- | Of a K or V vector: mantissa / 2^power, and whether it is the first or the last one of the list.
data KeyScale = KeyScale
  { mantissa :: Unsigned 11
  , power    :: Signed 6
  , oldest   :: Bool
  , newest   :: Bool
  } deriving (Generic, NFDataX, Show, Eq)

noScale :: KeyScale
noScale = KeyScale 0 0 False False

-- | From a request to its exponentials.
type ReadCycles = 18

-- | Size and query scales must not change from the first position until the list is complete.
{-# OPAQUE scores #-}
scores
  :: forall dom. HiddenClockResetEnable dom
  => Signal dom HeadSize
  -> Signal dom (Vec 4 QueryScale)
  -> Signal dom (Maybe (KeyScale, Vec 4 (Signed 48)))   -- ^ Q times K of one position
  -> Signal dom Position                                -- ^ request, once the list is complete
  -> ( Signal dom Bool                                  -- ^ the list is complete, for one cycle
     , Signal dom (Vec 4 (Unsigned 18)) )               -- ^ U1.17
scores size queries input request = (complete, bundle (map exponentialOf (zip (unbundle scores3) (unbundle best))))
 where
  pipe :: NFDataX a => a -> Signal dom a -> Signal dom a
  pipe = delay

  -- A number at the end of a name is the cycle after the input, further below after the request.
  key0 = maybe noScale fst <$> input
  dots1 = pipe (repeat 0) (maybe (repeat 0) (map truncateB . snd) <$> input) :: Signal dom (Vec 4 (Signed 23))
  mantissa1 = pipe 0 (mantissa <$> key0)

  scores10 :: Signal dom (Vec 4 (Signed 32))
  scores10 = bundle (zipWith scoreOf (unbundle queries) (unbundle dots1))
  scoreOf query dot1 = roundingShifter wide7 amount7
   where
    factor3 = pipe 0 (pipe 0 (mul <$> pipe 0 (fst <$> query) <*> mantissa1)) :: Signal dom (Unsigned 27)
    -- 28 x 23 bits: two DSP slices, split by hand ('wideProduct').
    wide7 = resize <$> (wideProduct 0 (fromIntegral <$> factor3 :: Signal dom (Signed 28)) (delayLine d2 0 dot1) :: Signal dom (Signed 51))
                :: Signal dom (Signed 53)
    -- The square root of the size, 8 or 16, is part of the shift. The shift is never negative for ordinary scales.
    amount1 = pipe 0 ((\s (_, e) k -> fromIntegral (max 0 ((if s == Elements64 then 19 else 20) + extend e + extend (power k) :: Signed 8))) <$> size <*> query <*> key0)
    amount7 = delayLine d6 0 amount1 :: Signal dom (Unsigned 6)

  valid10 = flagDelay d10 (isJust <$> input)
  first10 = delayLine d10 False (oldest <$> key0)
  complete = flagDelay d11 (maybe False (newest . fst) <$> input)

  best :: Signal dom (Vec 4 (Signed 32))
  best = pipe (repeat 0) ((\v f new old -> if not v then old else if f then new else zipWith max new old) <$> valid10 <*> first10 <*> scores10 <*> best)

  -- Two banks of 4,096 positions, each as deep as one UltraRAM.
  place10 = register 0 ((\v p -> if v then p + 1 else p) <$> valid10 <*> placeNow) :: Signal dom Position
  placeNow = mux (first10 .&&. valid10) 0 place10
  banks3 = map bank (0 :> 1 :> Nil) :: Vec 2 (Signal dom (Vec 4 (Signed 32)))
  bank b = pipe (errorX "score not read") (blockRamU NoClearOnReset (SNat @4096) (const (errorX "score not written")) (truncateB <$> request)
    ((\v p s -> if v && msb p == (b :: Bit) then Just (truncateB p :: Unsigned 12, s) else Nothing) <$> valid10 <*> placeNow <*> scores10))
  scores3 = pipe (errorX "score not read") ((\u a b -> if u == 0 then a else b) <$> delayLine d2 0 (msb <$> request) <*> head banks3 <*> last banks3)

  -- 2 cycles for the distance from the largest score, 13 for the exponential.
  exponentialOf (score, top) = exponential (pipe 0 (clipped <$> pipe 0 (sub <$> top <*> score)))
  clipped :: Signed 33 -> Unsigned 20
  clipped d = if d >= 1048576 then maxBound else truncateB (bitCoerce d :: Unsigned 33)
