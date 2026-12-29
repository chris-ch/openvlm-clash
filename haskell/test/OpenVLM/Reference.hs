-- Copied from openllm-clash, commit 425b9d6 (branch split-multipliers), haskell/test/OpenLLM/Reference.hs, under the MIT licence:
-- Copyright (c) 2025-2026 Christophe Alexandre. Changed here: the module names; only the steps that the tests here use.
-- | doc/qwen3-numerics.md in plain integers, for tests with random inputs.
module OpenVLM.Reference
  ( rounded, saturatedTo, exponential, rmsnorm, rotated
  ) where

import Data.Bits (shiftL, shiftR, (.&.))
import Prelude

rounded :: Integer -> Int -> Integer
rounded x n | n > 0 = (x + 1 `shiftL` (n - 1)) `shiftR` n
        | otherwise = x `shiftL` negate n

saturatedTo :: Int -> Integer -> Integer
saturatedTo bits = max (negate (1 `shiftL` (bits - 1))) . min (1 `shiftL` (bits - 1) - 1)

bitLength :: Integer -> Int
bitLength 0 = 0
bitLength x = 1 + bitLength (x `div` 2)

-- | Needs the table 2^-x.
exponential :: [Integer] -> Integer -> Integer
exponential table d = rounded (y0 - rounded ((y0 - y1) * rest) 10) (3 + fromInteger (t `shiftR` 18))
 where
  t = rounded (d * 94548) 14
  index = fromInteger ((t `shiftR` 10) .&. 255)
  rest = t .&. 1023
  y0 = table !! index
  y1 = table !! (index + 1)

-- | Needs the two tables of 1/sqrt(x), from 1 to 2 and from 2 to 4. Arguments: elements, weights.
rmsnorm :: ([Integer], [Integer]) -> [Integer] -> [Integer] -> [Integer]
rmsnorm (low, high) xs ws = [saturatedTo 32 (rounded (saturatedTo 32 (rounded (x * y) (8 + half)) * w) 29) | (x, w) <- zip xs ws]
 where
  n = length xs
  s = sum [rounded (x * x) 10 | x <- xs] + constant
  p = bitLength s - 22 - logarithm
  (constant, logarithm) = case n of { 128 -> (537, 7); 256 -> (1074, 8); 512 -> (2147, 9); 2048 -> (8590, 11); _ -> error "size of the norm" }
  odd' = p `mod` 2
  top = if bitLength s >= 19 then s `shiftR` (bitLength s - 19) else s `shiftL` (19 - bitLength s)
  index = fromInteger ((top `shiftR` 10) .&. 255)
  table = if odd' == 1 then low else high
  y0 = table !! index
  y = y0 - rounded ((y0 - table !! (index + 1)) * (top .&. 1023)) 10
  half = (p - 2 + odd') `div` 2

-- | One pair of elements, with cos and sin.
rotated :: (Integer, Integer) -> (Integer, Integer) -> (Integer, Integer)
rotated (c, s) (a, b) = (saturatedTo 32 (rounded (a * c - b * s) 14), saturatedTo 32 (rounded (b * c + a * s) 14))
