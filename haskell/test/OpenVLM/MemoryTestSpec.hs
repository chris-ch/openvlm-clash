-- | The jobs of the memory test on the model of DRAM: a fill writes the pattern, a check finds it again in bursts of any size and
-- distance, counts the beats that differ, and adds up the words.
module OpenVLM.MemoryTestSpec (spec) where

import Clash.Prelude
import Control.Monad (forM_)
import qualified Data.IntMap.Strict as M
import Data.Maybe (listToMaybe)
import OpenVLM.Board.MemoryTest
import OpenVLM.Engine (Beat)
import OpenVLM.Memory (Address, Memory(..), Requests(..))
import OpenVLM.MemoryModel
import Test.Hspec
import qualified Prelude as P

-- | The results of each job, one after the other, and the memory afterwards.
run :: Bool -> M.IntMap Beat -> [Job] -> ([Results], M.IntMap Beat)
run pausing image jobs = (P.take (P.length jobs) [r | (True, r, _) <- steps], contents (P.last [m | (_, _, m) <- steps]))
 where
  steps = P.take 400000 (P.zip3 (list ended) (list results) (list models))
  (Requests{..}, ended, results) = withClockResetEnable clockGen resetGen enableGen (tester begin memory)
  models = states (Model image [] [] 0 pausing) burst taken writeRequest
  memory = Memory (accepting <$> models) (offered <$> models) (acceptingWrite <$> models) (visible <$> models)
  -- The next job starts once the one before has ended.
  queue = withClockResetEnable clockGen resetGen enableGen (register (jobs, False) (next <$> queue <*> ended))
  next (l, w) e
    | not w, (_ : rest) <- l = (rest, True)
    | e                      = (l, False)
    | otherwise              = (l, w)
  begin = (\(l, w) -> if w then Nothing else listToMaybe l) <$> queue

-- | The beats that a check reads.
placesOf :: Address -> Int -> Int -> Int -> [Address]
placesOf origin' amount' size' stride' =
  P.take amount' [origin' + P.fromIntegral (k * stride' + i) | k <- [0 ..], i <- [0 .. size' - 1]]

sumOf :: BitVector 32 -> [Address] -> BitVector 32
sumOf s places = P.sum [w | a <- places, w <- toList (unpack (patternAt s a) :: Vec 16 (BitVector 32))]

check :: Address -> Int -> Int -> Int -> BitVector 32 -> Job
check origin' amount' size' stride' = Job Check origin' (P.fromIntegral amount') (P.fromIntegral size') (P.fromIntegral stride')

spec :: Spec
spec = describe "Memory test" $ do
  let s = 0x9E3779B9
      shapes = [(64, 64), (16, 16), (4, 4), (1, 1), (5, 9), (64, 100)]
      jobs = Job Fill 1000 2000 64 64 s : [check 1000 300 n d s | (n, d) <- shapes]
  forM_ [False, True] $ \pausing -> do
    let (results, image) = run pausing M.empty jobs
    it ("fills the pattern, and checks it in bursts of 64, 16, 4, 1, 5 every 9 and 64 every 100 beats" P.++ (if pausing then ", with pauses" else "")) $ do
      M.toList image `shouldBe` [(P.fromIntegral a, patternAt s a) | a <- [1000 .. 2999]]
      [(received r, wrong r, checksum r) | r <- P.drop 1 results]
        `shouldBe` [(300, 0, sumOf s (placesOf 1000 300 n d)) | (n, d) <- shapes]
      P.all ((>= 100) . waited) (P.drop 1 results) `shouldBe` True

  it "counts the beats that are not the pattern" $ do
    let image = M.adjust (complementBit `flip` 77) 1010 (M.fromList [(P.fromIntegral a, patternAt s a) | a <- [1000 .. 1299]])
        (results, _) = run False image [check 1000 300 16 16 s, check 1000 300 16 16 (s + 1)]
    [(received r, wrong r) | r <- results] `shouldBe` [(300, 1), (300, 300)]
