-- | Number formats of the state unit, see doc/state-unit.md.
module OpenVLM.State.Format
  ( Slot, Side, Token, Row, Group, Quad, Exponent, Length, RowScale(..), Factor(..), TokenScales(..)
  , bitLength, magnitudeBits, lengthOf, lowered
  ) where

import Clash.Prelude

-- | Place of a table: the bank in the highest bit, then one of its 8 tables.
type Slot = Unsigned 4

-- | One of the two sets of token vectors: one is in use while the other one is filled.
type Side = Bit

type Token = Unsigned 2
type Row = Unsigned 7

-- | A row has 4 groups of 32 values.
type Group = Unsigned 2

-- | A row has 32 groups of 4 values. The group is in the upper 2 bits, the tile in the lower 3.
type Quad = Unsigned 5

type Exponent = Signed 7

-- | Bits of a number without its sign.
type Length = Unsigned 6

-- | A value of the row is m / 2^power, and -2^extent <= m < 2^extent.
data RowScale = RowScale
  { power  :: Exponent
  , extent :: Unsigned 4
  } deriving (Generic, NFDataX, Show, Eq)

-- | mantissa / 2^scaling
data Factor = Factor
  { mantissa :: Unsigned 17
  , scaling  :: Signed 9
  } deriving (Generic, NFDataX, Show, Eq)

data TokenScales = TokenScales
  { valueFactor  :: Factor         -- ^ for V in the change
  , sumFactor    :: Factor         -- ^ for K times state in the change
  , outputFactor :: Factor         -- ^ for Q times state in the result
  , decay        :: Unsigned 18    -- ^ U1.17, at most 1
  } deriving (Generic, NFDataX, Show, Eq)

-- | Bits that a number needs, without its sign: all bits that differ from the sign.
magnitudeBits :: (KnownNat n, KnownNat (n + 1)) => Signed (n + 1) -> BitVector n
magnitudeBits x = truncateB (pack (if x < 0 then complement x else x))

-- | Position of the highest one, counted from 1; 0 for zero.
bitLength :: BitVector 48 -> Length
bitLength bits = foldl (\old (i, b) -> if b == 0 then old else fromIntegral i * 8 + inByte b) 0 (zip (iterateI (+ 1) (0 :: Unsigned 3)) bytes)
 where
  bytes = reverse (unpack bits) :: Vec 6 (BitVector 8)
  inByte b = 8 - fromIntegral (countLeadingZeros b)

lengthOf :: KnownNat n => BitVector n -> Length
lengthOf = bitLength . resize

-- | Shift right in two cycles; the rest is cut off.
lowered
  :: forall a dom. (HiddenClockResetEnable dom, KnownNat a)
  => Signal dom (Signed a) -> Signal dom (Unsigned 6) -> Signal dom (Signed a)
lowered x n = delay 0 ((\v s -> v `shiftR` fromIntegral (s .&. 7)) <$> coarse <*> delay 0 n)
 where coarse = delay 0 ((\v s -> v `shiftR` fromIntegral (s .&. 56)) <$> x <*> n)
