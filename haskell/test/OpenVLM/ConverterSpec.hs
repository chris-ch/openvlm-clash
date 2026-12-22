-- | Compares the conversion to INT8 with the integers of python/encoder.py, in haskell/test/vectors/converter.txt, and the sums
-- of the squares with those of python/language.py, in language-converter.txt.
module OpenVLM.ConverterSpec (spec) where

import Clash.Prelude
import qualified Clash.Prelude as C
import qualified Data.List as L
import Data.Maybe (catMaybes, isJust)
import OpenVLM.Converter
import OpenVLM.Vectors
import Test.Hspec
import qualified Prelude as P

type Output = (Maybe (Vec 4 (Signed 8)), Maybe Scale, Maybe (Unsigned 22))

-- | Everything until 200 cycles after the last group.
outputs :: [Maybe Group] -> [Output]
outputs groups = P.take (P.length groups + 201) (sample @System (withClockResetEnable clockGen resetGen enableGen (bundle (converter input))))
 where
  input = fromList (Nothing : groups P.++ P.repeat Nothing)  -- the first cycle is the reset

groupsOf :: Case -> [Group]
groupsOf c =
  [ Group (vec fromInteger xs) (one "short" == 1) (n `mod` size == 0) (n `mod` (size * blocks) == 0)
  | (n, xs) <- P.zip [1 ..] (chunks 4 (field "x" c)) ]
 where
  one name = P.sum (field name c)
  size = fromInteger (one "size") `div` 4 :: Int
  blocks = fromInteger (one "blocks")

-- | The scales as (mantissa, exponent, whether it is the last one of its vector).
scalesOf :: Case -> [(Integer, Integer, Bool)]
scalesOf c = P.concat [ [ (m, e, i == P.length ms) | (i, m) <- P.zip [1 ..] ms ] | (ms, e) <- P.zip (chunks blocks (field "m" c)) (field "e" c) ]
 where blocks = P.sum (P.map fromInteger (field "blocks" c))

-- | The sum of the squares of each block: from language.py where the case has it, otherwise from the INT8 values of the case.
squaresOf :: Case -> [Integer]
squaresOf c
  | P.any ((== "squares") . P.fst) c = field "squares" c
  | otherwise = P.map (P.sum . P.map (\x -> x * x)) (chunks (fromInteger (P.sum (field "size" c))) (field "q" c))

titleOf :: Case -> String
titleOf = P.concatMap P.fst . P.take 1

stalling :: [Maybe a] -> [Maybe a]
stalling = P.concat . P.zipWith (\n g -> P.replicate n Nothing P.++ [g]) (P.cycle [0, 0, 1, 0, 7, 0, 0, 2, 0, 0, 0])

spec :: Spec
spec = parallel $ describe "Conversion to INT8" $ do
  text <- runIO (P.readFile "test/vectors/converter.txt")
  language <- runIO (P.readFile "test/vectors/language-converter.txt")
  let all' = cases text P.++ cases language
      check cs groups = do
        let os = outputs groups
        [ toInteger x | (Just v, _, _) <- os, x <- C.toList v ] `shouldMatch` P.concatMap (field "q") cs
        [ toInteger x | (_, _, Just x) <- os ] `shouldMatch` P.concatMap squaresOf cs
        let found = [ (toInteger (mantissa s), toInteger (power s), final s) | (_, Just s, _) <- os ]
            wanted = P.concatMap scalesOf cs
        P.length found `shouldBe` P.length wanted
        P.take 3 [ (i, f, w) | (i, f, w) <- L.zip3 [0 :: Int ..] found wanted, f /= w ] `shouldBe` []
      together = P.concatMap (P.map Just . groupsOf)
  P.mapM_ (\c -> it (P.drop 5 (titleOf c)) (check [c] (together [c]))) all'
  it "all of them right after each other" (check all' (together all'))
  it "in the opposite order" (check (P.reverse all') (together (P.reverse all')))
  it "with pauses in the input" (check all' (stalling (together all')))
  it "four values per cycle, without a pause" $ do
    let c = P.filter ((== "name heads of 64") . titleOf) all'
        os = [ v | (v, _, _) <- outputs (together (P.concat (P.replicate 5 c))) ]
        busy = L.dropWhileEnd (not . isJust) (P.dropWhile (not . isJust) os)
    P.length busy `shouldBe` P.length (catMaybes busy)
