-- Copied from openllm-clash, commit 425b9d6 (branch split-multipliers), haskell/test/OpenLLM/VectorUnitSpec.hs, under the MIT licence:
-- Copyright (c) 2025-2026 Christophe Alexandre. Changed here: the module names, and the vector unit, which is ours with the norms,
-- the rotation and the addition of openllm-clash's inside: its SiLU and the vectors of Qwen3-1.7B are gone, the tables come from
-- python/encoder_vectors.py.
module OpenVLM.VectorUnitSpec (spec) where

import Clash.Prelude
import qualified Data.List as L
import Data.Maybe (catMaybes)
import qualified OpenVLM.Reference as Reference
import OpenVLM.Vectors (cases, field, named)
import OpenVLM.VectorUnit
import Test.Hspec
import Test.QuickCheck
import qualified Prelude as P

data Step
  = Input Group
  | Pause
  | Ready      -- ^ wait until no measurement is in progress
  deriving (Generic, NFDataX, Show)

-- | A complete vector operation.
data Job
  = Norm [Integer] [Integer]
  | Rotated [(Integer, Integer)] [(Integer, Integer)]  -- ^ pairs, and cos and sin for each
  | Sum [Integer] [Integer]
  deriving (Show)

chunks :: Int -> [a] -> [[a]]
chunks _ [] = []
chunks n xs = let (a, b) = L.splitAt n xs in a : chunks n b

groups :: Operation -> [Integer] -> [Integer] -> [Step]
groups op xs ys =
  [ Input (Group op (vec a) (vec b) (repeat 0) 0 (i == P.length xs `div` 4))
  | (i, a, b) <- L.zip3 [1 ..] (chunks 4 xs) (chunks 4 ys) ]
 where
  vec = L.foldr (\x r -> fromInteger x +>> r) (repeat 0)

flat :: [(a, a)] -> [a]
flat = P.concatMap (\(a, b) -> [a, b])

steps :: Job -> [Step]
steps job = case job of
  Norm xs ws -> [Ready] P.++ groups (Measurement size) xs xs P.++ [Ready] P.++ groups Normalisation xs ws
   where size = case P.length xs of { 128 -> Elements128; 256 -> Elements256; _ -> Elements2048 }
  Rotated ps cs -> groups Rotation (flat ps) (flat cs)
  Sum xs ys  -> groups Addition xs ys

expected :: ([Integer], [Integer]) -> Job -> [Integer]
expected (lowTable, highTable) job = case job of
  Norm xs ws -> Reference.rmsnorm (lowTable, highTable) xs ws
  Rotated ps cs -> flat (P.zipWith Reference.rotated cs ps)
  Sum xs ys  -> P.zipWith (\x y -> Reference.saturatedTo 32 (x + y)) xs ys

-- | The results of each vector.
unitResults :: [Step] -> [[Integer]]
unitResults list = resultGroups (catMaybes (sampleN (P.length list + 40 * (1 + P.length [() | Ready <- list]) + 30) output))
 where
  resultGroups [] = []
  resultGroups rs = case L.break P.snd rs of
    (earlier, end : rest) -> P.concatMap (P.map toInteger . toList . P.fst) (earlier P.++ [end]) : resultGroups rest
    _ -> error "a vector without an end"
  output = withClockResetEnable clockGen resetGen enableGen harness
  harness :: HiddenClockResetEnable System => Signal System (Maybe (Vec 4 (Signed 32), Bool))
  harness = o
   where
    outputs = vectorUnit input
    o = results <$> outputs
    waiting = register (Pause : list) (next <$> (ready <$> outputs) <*> waiting)
    next False w@(Ready : _) = w
    next _ w = P.drop 1 w
    input = (\case { (Input g : _) -> Just g; _ -> Nothing }) <$> waiting

withGaps :: [Step] -> Gen [Step]
withGaps xs = P.concat <$> P.mapM (\x -> do { n <- frequency [(6, pure 0), (1, choose (1, 3))]; pure (P.replicate n Pause P.++ [x]) }) xs

spec :: Spec
spec = describe "Vector unit, the random tests of openllm-clash" $ do
  written <- runIO (cases <$> P.readFile "test/vectors/tables.txt")
  let table = named "tables" written
      lowTable = field "rsqrt_1_to_2" table
      highTable = field "rsqrt_2_to_4" table
      expectation jobs list = unitResults list === P.map (expected (lowTable, highTable)) jobs

  it "has the table of the square root of the Python model" $ do
    let differences t = P.zipWith (-) (P.drop 1 t) t
        ints f = P.map f (toList rootTable)
    ints (toInteger . P.fst) `shouldBe` P.take 256 lowTable P.++ P.take 256 highTable
    ints (toInteger . P.snd) `shouldBe` P.map negate (differences lowTable P.++ differences highTable)

  it "computes any sequence of norms, rotations and additions without pauses in between" $
    withMaxSuccess 100 $ forAll (choose (1, 5)) $ \count -> forAll (vectorOf count anyJob) $ \jobs ->
      expectation jobs (P.concatMap steps jobs)

  it "computes any sequence of them with gaps" $
    withMaxSuccess 60 $ forAll (choose (1, 5)) $ \count -> forAll (vectorOf count anyJob) $ \jobs ->
      forAll (withGaps (P.concatMap steps jobs)) $ \list -> expectation jobs list

  it "survives the largest possible vector" $ do
    let job = Norm (P.replicate 2048 (-(2 P.^ (31 :: Int)))) (P.replicate 2048 (2 P.^ (31 :: Int) - 1))
    unitResults (steps job) `shouldBe` [expected (lowTable, highTable) job]
 where
  anyJob = oneof
    [ Norm <$> numbers 128 <*> numbers 128
    , Norm <$> numbers 256 <*> numbers 256
    , sized' (\n -> Rotated <$> (P.zip <$> numbers (n `div` 2) <*> numbers (n `div` 2)) <*> vectorOf (n `div` 2) turn)
    , sized' (\n -> Sum <$> numbers n <*> numbers n) ]
  sized' f = choose (1, 16) >>= f . (4 *)
  turn = (,) <$> choose (-16384, 16384) <*> choose (-16384, 16384)
  -- Vectors of any magnitude, with some values at its limits.
  numbers :: Int -> Gen [Integer]
  numbers n = do
    size <- choose (0, 31 :: Int)
    let limit = 2 P.^ size :: Integer
    vectorOf n (frequency [(8, choose (-limit, limit - 1)), (1, pure (-limit)), (1, pure (limit - 1))])
