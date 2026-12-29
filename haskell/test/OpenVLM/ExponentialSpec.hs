-- Copied from openllm-clash, commit 425b9d6 (branch split-multipliers), haskell/test/OpenLLM/ExponentialSpec.hs, under the MIT licence:
-- Copyright (c) 2025-2026 Christophe Alexandre. Changed here: the module names, and the vectors, which python/encoder_vectors.py
-- writes here in test/vectors/tables.txt.
module OpenVLM.ExponentialSpec (spec) where

import Clash.Prelude
import OpenVLM.Exponential (differences, exponential, powers)
import qualified OpenVLM.Reference as Reference
import OpenVLM.Vectors (cases, field, named)
import Test.Hspec
import Test.QuickCheck
import qualified Prelude as P

unitResults :: [Integer] -> [Integer]
unitResults distances = P.map toInteger (P.drop 13 (sampleN (P.length distances + 13) output))
 where
  output = withClockResetEnable @System clockGen resetGen enableGen
             (exponential (fromList (P.map fromInteger distances P.++ P.repeat 0)))

spec :: Spec
spec = describe "Exponential" $ do
  written <- runIO (cases <$> P.readFile "test/vectors/tables.txt")
  let table = field "exp2" (named "tables" written)
      vectors = named "exponential" written

  it "has the table of the Python model" $ do
    P.map toInteger (toList powers) `shouldBe` P.take 256 table
    P.map toInteger (toList differences) `shouldBe` P.zipWith (-) table (P.drop 1 table)

  it "reproduces the Python model, one value per cycle" $ do
    let inRange = [(d, y) | (d, y) <- P.zip (field "distance" vectors) (field "y" vectors), d < 1048576]
    P.length inRange `shouldSatisfy` (> 100)
    unitResults (P.map P.fst inRange) `shouldBe` P.map P.snd inRange

  it "agrees with the reference for random distances" $
    forAll (vectorOf 500 (choose (0, 1048575))) $ \ds -> unitResults ds === P.map (Reference.exponential table) ds

  it "gives 0 for the largest input, so that larger distances can be clipped to it" $
    unitResults [1048575] `shouldBe` [0]
