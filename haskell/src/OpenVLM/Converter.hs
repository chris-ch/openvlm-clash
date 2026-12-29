-- | Converts S16.16 to INT8, four values per cycle without a pause, with a scale for every block of 64, 128 or 256 values, and
-- the sum of the squares of the INT8 values of each block, for |q| and |k| of the state unit.
-- The arithmetic is in doc/encoder.md and doc/language.md, and in python/encoder.py and python/language.py bit for bit.
--
-- The scale depends on the largest value of a block, so values wait in a memory until the scale of their block is known.
-- Meanwhile the next blocks arrive.
module OpenVLM.Converter
  ( Group(..), Scale(..), converter, converterTop
  ) where

import Clash.Prelude
import Data.Maybe (fromMaybe, isJust)
import OpenVLM.Arithmetic (delayLine, divider, flagDelay, leadingZeros, roundingShifter, wideProduct)

-- | A block has at least 16 groups and at most 64.
data Group = Group
  { values    :: Vec 4 (Signed 32)
  , short     :: Bool    -- ^ mantissa of 11 bits, for K and V, instead of 16; the same in a whole block
  , blockEnd  :: Bool
  , vectorEnd :: Bool    -- ^ only at the end of a block
  } deriving (Generic, NFDataX, Show, Eq)

-- | Values stand for q * mantissa / 2^power, in units of 2^-16. All blocks of a vector have the same power.
data Scale = Scale
  { mantissa :: Unsigned 16
  , power    :: Signed 6
  , final    :: Bool     -- ^ the last block of the vector
  } deriving (Generic, NFDataX, Show, Eq)

-- | Values and scales come in the order of the input, of any mix of block sizes. The scales of a vector follow each
-- other once its last block is known. A vector has at most 100 blocks. The sum of the squares of a block comes 2 cycles after
-- its last values.
{-# OPAQUE converter #-}
converter
  :: forall dom. HiddenClockResetEnable dom
  => Signal dom (Maybe Group)
  -> (Signal dom (Maybe (Vec 4 (Signed 8))), Signal dom (Maybe Scale), Signal dom (Maybe (Unsigned 22)))
converter input = (converted, scales, squares)
 where
  pipe :: NFDataX a => a -> Signal dom a -> Signal dom a
  pipe = delay

  -- A number at the end of a name is the cycle after the last group of a block.
  valid0 = isJust <$> input
  group0 = fromMaybe (Group (repeat 0) False False False) <$> input
  first0 = register True ((\v g old -> if v then blockEnd g else old) <$> valid0 <*> group0 <*> first0)

  -- The largest magnitude, at least 4.
  magnitudes1 = pipe (repeat 0) (map magnitude . values <$> group0)
  magnitude x = bitCoerce (if x < 0 then negate x else x) :: Unsigned 32   -- right for -2^31 too
  pairs2 = pipe (repeat 0) ((\v -> zipWith max (takeI v) (dropI v)) <$> magnitudes1) :: Signal dom (Vec 2 (Unsigned 32))
  largest3 = pipe 0 ((\p -> max (head p) (last p)) <$> pairs2)
  peak4 = pipe 4 ((\v new x old -> if v then max x (if new then 4 else old) else old) <$> flagDelay d3 valid0 <*> delayLine d3 False first0 <*> largest3 <*> peak4)
  close4 = flagDelay d4 (blockEnd <$> group0)
  short4 = delayLine d4 False (short <$> group0)

  -- Mantissa: the peak, shifted so that the quotient has all its bits, divided by 127. If rounding up makes the quotient one bit
  -- too long, the exponent is one less.
  zeros5 = pipe 0 (leadingZeros <$> peak4)
  normal6 = pipe 0 (shiftL <$> pipe 0 peak4 <*> (fromIntegral <$> zeros5)) :: Signal dom (Unsigned 32)
  short6 = delayLine d2 False short4
  rounded :: Int -> Int -> Signal dom (Unsigned 40)
  rounded long brief = pipe 0 ((\s n -> (extend n `shiftL` (if s then brief else long)) + (127 `shiftL` 15)) <$> short6 <*> normal6)
  usual7 = rounded 7 2
  halved7 = rounded 6 1
  short7 = pipe False short6
  long8 = pipe False ((\s x -> x >= 127 `shiftL` (if s then 27 else 32)) <$> short7 <*> usual7)
  dividend9 = pipe 0 (mux long8 (pipe 0 halved7) (pipe 0 usual7))
  power9 = pipe 0 ((\s z l -> (if s then -14 else -9) + fromIntegral z - (if l then 1 else 0)) <$> pipe False short7 <*> delayLine d3 0 zeros5 <*> long8) :: Signal dom (Signed 6)
  close9 = flagDelay d5 close4
  mantissa30 = pipe 0 (truncateB <$> quotients close9 (bundle (dividend9, pure (127 `shiftL` 16)))) :: Signal dom (Unsigned 16)

  -- One division takes longer than a short block, so two dividers take turns.
  quotients :: Signal dom Bool -> Signal dom (Unsigned 40, Unsigned 24) -> Signal dom (Unsigned 19)
  quotients start division = fromMaybe 0 <$> ((<|>) <$> turn False <*> turn True)
   where
    second = register False (xor <$> start <*> second)
    turn t = divider ((\s now d -> if s && now == t then Just d else Nothing) <$> start <*> second <*> division)

  close30 = flagDelay d21 close9
  short30 = delayLine d21 False (delayLine d2 False short7)
  power30 = delayLine d21 0 power9
  reciprocal51 = pipe 0 (bitCoerce . truncateB @_ @18 @1 <$> quotients close30 ((\s m -> (if s then 1 `shiftL` 26 else 1 `shiftL` 31, resize m)) <$> short30 <*> mantissa30)) :: Signal dom (Signed 18)
  amount51 = delayLine d20 0 (pipe 0 ((\s e -> fromIntegral ((if s then 26 else 31) - extend e :: Signed 8)) <$> short30 <*> power30)) :: Signal dom (Unsigned 6)
  close51 = flagDelay d21 close30

  -- Values wait here, at most 118 groups, and up to 8 reciprocals.
  counter :: (KnownNat n) => Signal dom Bool -> Signal dom (Unsigned n)
  counter event = let n = register 0 ((\e x -> if e then x + 1 else x) <$> event <*> n) in n
  arrived = counter valid0 :: Signal dom (Unsigned 7)
  known = counter close51 :: Signal dom (Unsigned 4)
  leaving = (/=) <$> known <*> block
  block = counter ((&&) <$> leaving <*> (snd <$> waiting))
  waiting = asyncRam d128 (counter leaving) ((\v a g -> if v then Just (a, (values g, blockEnd g)) else Nothing) <$> valid0 <*> arrived <*> group0)
  factor = asyncRam d16 block ((\c a r n -> if c then Just (a, (r, n)) else Nothing) <$> close51 <*> known <*> reciprocal51 <*> amount51)

  -- 1 cycle for the memories, 5 for the product (two DSP slices, 'wideProduct'), 3 for rounding, 1 for clipping.
  converted = (\v x -> if v then Just x else Nothing) <$> flagDelay d10 leaving <*> bundle (map scaled (unbundle (pipe (repeat 0) (fst <$> waiting))))
  factor1 = pipe (0, 0) factor
  scaled x = pipe 0 (clipped <$> roundingShifter wide (delayLine d5 0 (snd <$> factor1)))
   where
    product' = pipe 0 (wideProduct 0 x (fst <$> factor1)) :: Signal dom (Signed 50)
    wide = resize <$> product' :: Signal dom (Signed 52)
  clipped :: Signed 16 -> Signed 8
  clipped = truncateB . max (-127) . min 127

  -- The squares of the four values, then their sum over the block: at most 256 times 127^2, below 2^22.
  ends10 = flagDelay d10 ((&&) <$> leaving <*> (snd <$> waiting))
  group11 = pipe Nothing (fmap (sum . map (\x -> extend (bitCoerce (truncateB (mul x x :: Signed 16) :: Signed 15) :: Unsigned 15))) <$> converted)
            :: Signal dom (Maybe (Unsigned 16))
  end11 = pipe False ends10
  fresh11 = register True (mux (isJust <$> group11) end11 fresh11)
  total12 = pipe 0 ((\g f old -> maybe old (\x -> resize x + (if f then 0 else old)) g) <$> group11 <*> fresh11 <*> total12) :: Signal dom (Unsigned 22)
  squares = (\e t -> if e then Just t else Nothing) <$> pipe False end11 <*> total12

  -- The smallest exponent of a vector is known at its end. Then its mantissas are shifted to it.
  end30 = flagDelay (SNat @30) (vectorEnd <$> group0)
  lowest30 = (\new e old -> if new then e else min e old) <$> newVector <*> power30 <*> lowest
  lowest = pipe 0 (mux close30 lowest30 lowest)
  newVector = register True (mux close30 end30 newVector)

  shifting = (/=) <$> vectors <*> vector
  vectors = counter end30 :: Signal dom (Unsigned 4)
  vector = counter ((\s (_, _, e) -> s && e) <$> shifting <*> stored)
  stored = asyncRam d128 (counter shifting :: Signal dom (Unsigned 7)) ((\c n m p e -> if c then Just (n, (m, p, e)) else Nothing) <$> close30 <*> counter close30 <*> mantissa30 <*> power30 <*> end30)
  shared = asyncRam d16 vector ((\e n l -> if e then Just (n, l) else Nothing) <$> end30 <*> vectors <*> lowest30)
  mantissas = roundingShifter (pipe 0 ((\(m, _, _) -> fromIntegral m) <$> stored) :: Signal dom (Signed 19))
                              (pipe 0 ((\(_, p, _) l -> fromIntegral (extend p - extend l :: Signed 7)) <$> stored <*> shared)) :: Signal dom (Signed 18)
  scales = (\v m (l, e) -> if v then Just (Scale (fromIntegral m) l e) else Nothing)
       <$> flagDelay d4 shifting <*> mantissas <*> delayLine d4 (0, False) ((\l (_, _, e) -> (l, e)) <$> shared <*> stored)

{-# ANN converterTop
  (Synthesize
    { t_name   = "converter"
    , t_inputs = [ PortName "clk", PortName "rst", PortName "en", PortName "group" ]
    , t_output = PortProduct "" [ PortName "converted", PortName "scales", PortName "squares" ]
    }) #-}
{-# OPAQUE converterTop #-}
converterTop
  :: Clock System -> Reset System -> Enable System
  -> Signal System (Maybe Group)
  -> (Signal System (Maybe (Vec 4 (Signed 8))), Signal System (Maybe Scale), Signal System (Maybe (Unsigned 22)))
converterTop = exposeClockResetEnable $ \group ->
  let (converted, scales, squares) = converter (register Nothing group)
  in (register Nothing converted, register Nothing scales, register Nothing squares)
