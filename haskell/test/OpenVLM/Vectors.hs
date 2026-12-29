-- | Reading the test vectors that the Python programs write.
module OpenVLM.Vectors
  ( Case, cases, named, field, chunks, vec, shouldMatch
  ) where

import Clash.Prelude
import qualified Data.List as L
import Data.Maybe (fromMaybe)
import Test.Hspec
import qualified Prelude as P

type Case = [(String, [Integer])]

cases :: String -> [Case]
cases = P.map (P.map parsed) . blocks . P.lines
 where
  parsed l = let (name, rest) = P.break (== ':') l in (name, P.map P.read (P.words (P.drop 1 rest)))
  blocks ls = case P.dropWhile P.null ls of
    []  -> []
    ls' -> let (b, rest) = P.break P.null ls' in b : blocks rest

-- | The case written with this name.
named :: String -> [Case] -> Case
named name all' = case [ rest | (title, _) : rest <- all', title == "name " P.++ name ] of
  [c] -> c
  _ -> P.error ("not exactly one case named " P.++ name)

field :: String -> Case -> [Integer]
field name = fromMaybe (P.error ("no field " P.++ name)) . P.lookup name

chunks :: Int -> [a] -> [[a]]
chunks _ [] = []
chunks n xs = let (a, b) = P.splitAt n xs in a : chunks n b

vec :: KnownNat n => (Integer -> a) -> [Integer] -> Vec n a
vec f xs = P.foldr (\x v -> fst (shiftInAt0 v (f x :> Nil))) (repeat (f 0)) xs

-- | Only the first differences: place, found, expected. Whole lists would take minutes to print.
shouldMatch :: [Integer] -> [Integer] -> Expectation
shouldMatch found expected = do
  P.length found `shouldBe` P.length expected
  P.take 3 [ d | d@(_, a, b) <- L.zip3 [0 :: Int ..] found expected, a /= b ] `shouldBe` []
