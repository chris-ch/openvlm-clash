-- | Turns the sums of a sweep into the change of the state, or into results.
--
-- Both are (v * a) -+ (sum * b), with a and b as mantissa and exponent. Two passes over 32 groups of 4 elements: the first
-- one calculates in full width, the second one shifts into the final format, because the shift depends on the largest value.
module OpenVLM.State.Combiner
  ( Purpose(..), Change(..), combiner, combinerCycles
  ) where

import Clash.Prelude
import Data.Maybe (isJust)
import OpenLLM.Arithmetic (delayLine, flagDelay, roundingShifter, saturated)
import OpenVLM.State.Format

data Purpose = ForChange | ForOutput
  deriving (Generic, NFDataX, Show, Eq)

-- | An element of the change is c / 2^changeExponent, and -2^changeLength <= c < 2^changeLength.
data Change = Change
  { changeExponent :: Signed 10
  , changeLength   :: Unsigned 5   -- ^ 11 to 17
  } deriving (Generic, NFDataX, Show, Eq)

-- | From the start until the last element has been delivered.
combinerCycles :: Index 128
combinerCycles = 106

{-# OPAQUE combiner #-}
combiner
  :: forall dom. HiddenClockResetEnable dom
  => Signal dom (Maybe Purpose)               -- ^ start; may come again after 'combinerCycles'
  -> Signal dom Factor                        -- ^ for the sums, constant from the start to the end
  -> Signal dom Factor                        -- ^ for V, only used for the change; also constant
  -> Signal dom (Signed 10)                   -- ^ exponent of the sums
  -> Signal dom Length                        -- ^ of the longest sum
  -> Signal dom (Vec 4 (Signed 48))           -- ^ sums, in the cycle after their place
  -> Signal dom (Vec 4 (Signed 8))            -- ^ V, in the cycle after its place
  -> ( Signal dom Quad                        -- ^ place of the sums and of V
     , Signal dom (Maybe (Quad, Vec 4 (Signed 18)))    -- ^ change
     , Signal dom (Maybe (Quad, Vec 4 (Signed 32)))    -- ^ results, S16.16
     , Signal dom Change )                    -- ^ of the last change
combiner start sumBy valueBy sumExponent sumLength sums values = (firstPlace, changes, results, lastChange)
 where
  pipe :: NFDataX a => a -> Signal dom a -> Signal dom a
  pipe = delay

  purpose = register ForChange (maybe <$> purpose <*> pure id <*> start)
  isOutput = (== ForOutput) <$> purpose

  time :: Signal dom (Index 128)
  time = register maxBound ((\s t -> if isJust s then 0 else satSucc SatBound t) <$> start <*> time)
  placeFrom :: Index 128 -> Index 128 -> Maybe Quad
  placeFrom t0 t = if t >= t0 && t < t0 + 32 then Just (fromIntegral (t - t0)) else Nothing
  pass1 = placeFrom 14 <$> time
  pass2 = placeFrom 66 <$> time
  firstPlace = maybe 0 id <$> pass1

  -- Common exponent of both products. It is as fine as the sums allow in 27 bits, and at most 9 more than that of a.
  -- Everything here is constant long before it is needed.
  fineExponent = pipe 0 ((\f e -> e + 16 + resize (scaling f)) <$> sumBy <*> sumExponent) :: Signal dom (Signed 10)
  limited = pipe 0 ((\e n -> e - fromIntegral (if n > 26 then n - 26 else 0)) <$> fineExponent <*> sumLength)
  valueExponent = pipe 0 ((\o f -> if o then 100 else resize (scaling f)) <$> isOutput <*> valueBy) :: Signal dom (Signed 10)
  common = pipe 0 (min <$> limited <*> ((+ 9) <$> valueExponent))
  sumShift = pipe 0 (clippedShift <$> pipe 0 (sub' <$> fineExponent <*> common))
  valueShift = pipe 0 (clippedShift <$> pipe 0 ((\a b -> a - b + 9) <$> valueExponent <*> common))
  sub' a b = a - b :: Signed 10
  clippedShift :: Signed 10 -> Unsigned 6
  clippedShift n | n < 0     = 0
                 | n > 63    = 63
                 | otherwise = fromIntegral n
  valueFactor' = truncateB <$> lowered (pipe 0 ((\o f -> if o then 0 else bitCoerce (0 :: Unsigned 1, mantissa f, 0 :: Unsigned 9)) <$> isOutput <*> valueBy)) valueShift
    :: Signal dom (Signed 27)
  sumFactor' = pipe 0 ((\o f -> let m = bitCoerce (0 :: Bit, mantissa f) :: Signed 18 in if o then m else negate m) <$> isOutput <*> sumBy)

  -- First pass: 1 cycle for the memory, 3 to shift, 4 for the products and their sum.
  wide = bundle (zipWith wideLane (unbundle (pipe (repeat 0) sums)) (unbundle (delayLine d5 (repeat 0) values)))
   where
    wideLane x v = pipe 0 ((\a b -> resize a + resize b) <$> pipe 0 bySum <*> byValue) :: Signal dom (Signed 46)
     where
      short = roundingShifter (resize <$> x :: Signal dom (Signed 50)) sumShift :: Signal dom (Signed 27)
      bySum = pipe 0 (mul <$> pipe 0 short <*> pipe 0 sumFactor') :: Signal dom (Signed 45)
      byValue = pipe 0 (mul <$> pipe 0 v <*> pipe 0 valueFactor') :: Signal dom (Signed 35)
  arriving = foldl (\s _ -> register Nothing s) pass1 (repeat () :: Vec 9 ())
  stored = pipe (repeat 0) (asyncRam d32 (maybe 0 id <$> pass2) ((\p w -> (, w) <$> p) <$> arriving <*> wide))

  used :: Signal dom (BitVector 45)
  used = register 0 ((\s p b old -> if isJust s then 0 else if p then old .|. b else old)
                     <$> start <*> flagDelay d1 (isJust <$> arriving) <*> pipe 0 (fold (.|.) . map magnitudeBits <$> wide) <*> used)
  longest = pipe 0 (lengthOf <$> used)

  -- Second pass: 1 cycle for the memory, 3 to shift, 1 to clip.
  drop' = pipe 0 ((\o n e -> if o then clippedShift (e - 16) else (if n > 17 then n - 17 else 0)) <$> isOutput <*> longest <*> common)
  final :: Signal dom (Vec 4 (Signed 32))
  final = traverse (\x -> roundingShifter (resize <$> x :: Signal dom (Signed 50)) drop') (sequenceA stored)
  leaving = foldl (\s _ -> register Nothing s) pass2 (repeat () :: Vec 5 ())
  delivery :: NFDataX a => Purpose -> (Signed 32 -> a) -> a -> Signal dom (Maybe (Quad, Vec 4 a))
  delivery p f zero = (\ok q v -> if ok == p then (, v) <$> q else Nothing) <$> purpose <*> leaving <*> pipe (repeat zero) (map f <$> final)
  changes = delivery ForChange saturated 0
  results = delivery ForOutput id 0

  lastChange = pipe (Change 0 11) ((\t p e d n old -> if t == 80 && p == ForChange then Change (e - fromIntegral d) (within n) else old)
                                   <$> time <*> purpose <*> common <*> drop' <*> longest <*> lastChange)
  within n = truncateB (max 11 (min 17 n))
