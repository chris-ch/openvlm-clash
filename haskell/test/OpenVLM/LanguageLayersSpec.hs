-- | Runs passes of the language part on a memory with real weights, and compares the memory afterwards with
-- python/language_memory.py. The memory images are too large for the repository; `make chip35-language-memory` writes them.
module OpenVLM.LanguageLayersSpec (spec) where

import Clash.Prelude
import qualified Data.ByteString as B
import qualified Data.IntMap.Strict as M
import Debug.Trace (trace)
import OpenVLM.Engine (Beat)
import OpenVLM.Language.Layers
import OpenVLM.Memory (Memory(..), Requests(..))
import OpenVLM.MemoryModel
import OpenVLM.Vectors
import System.Directory (doesFileExist)
import Test.Hspec
import qualified Prelude as P

-- | The memory once the pass is done, and the number of cycles; Nothing if they take more than the limit.
run :: Bool -> Int -> M.IntMap Beat -> Start -> Maybe (M.IntMap Beat, Int)
run pausing limit memoryImage setting = finish (P.zip3 [0 ..] (list progress) (list models))
 where
  (progress, Requests{..}) = withClockResetEnable clockGen resetGen enableGen (layers (fromList (Nothing : Nothing : Just setting : P.repeat Nothing)) memory)
  models = states (Model memoryImage [] [] 0 pausing) burst taken writeRequest
  memory = Memory (accepting <$> models) (offered <$> models) (acceptingWrite <$> models) (visible <$> models)
  finish ((i, p, m) : rest)
    | i > limit = trace ("      stopped in " P.++ show p) Nothing
    | i > 4 && step p == Idle = Just (contents m, i)
    | i `P.mod` 200000 == 0 = trace ("      cycle " P.++ show i P.++ ": " P.++ show p) (finish rest)
    | otherwise = finish rest
  finish [] = Nothing

-- | The two passes of one folder: positions 0 to 3, then 4 and 5.
passes :: String -> String -> Bool -> Spec
passes name title pausing = do
  let path = "../data/results/" P.++ name P.++ "/"
  present <- runIO (doesFileExist (path P.++ "layout.txt"))
  if not present then it title (pendingWith ("make chip35-language-memory, for " P.++ name)) else do
    text <- runIO (P.readFile (path P.++ "layout.txt"))
    let layout = P.concat (P.take 1 (cases text))
        value key = fromInteger (P.sum (field key layout)) :: Int
        address key = fromIntegral (value key)
        positions = value "positions"
        firstPass = value "first"
        parts = [("x", value "hidden", value "hidden" + 160 * positions), ("K and V with their scales", value "keys", value "states")
                , ("state", value "states", value "history"), ("history", value "history", value "size")]
        setting f n = Start (fromIntegral f) (fromIntegral n) (fromIntegral (value "first_layer")) (fromIntegral (value "layers")) (fromIntegral (value "context"))
                            (address "weights") (address "hidden") (address "angles") (address "keys") (address "values")
                            (address "key_scales") (address "value_scales") (address "states") (address "history")
        check from to start = do
          let dump = "../temp/" P.++ name P.++ "-after-" P.++ to
          initial <- beatsOf <$> B.readFile (path P.++ from)
          expected <- beatsOf <$> B.readFile (path P.++ to)
          case run pausing 9000000 initial start of
            Nothing -> expectationFailure "not done after 9 million cycles"
            Just (found, n) -> do
              let wrong = differences parts found expected
              if P.null wrong then pure () else B.writeFile dump (bytesOf (value "size") found)
              wrong `shouldBe` []
              P.putStrLn ("      " P.++ show n P.++ " cycles")
    it (title P.++ ": positions 0 to " P.++ show (firstPass - 1)) $
      check "before.bin" "after-first.bin" (setting (0 :: Int) firstPass)
    it (title P.++ ": positions " P.++ show firstPass P.++ " to " P.++ show (positions - 1)) $
      check "after-first.bin" "after-second.bin" (setting firstPass (positions - firstPass))

-- | Slow: minutes for each. `make hardware-test-language` runs them, `make hardware-test` leaves them out.
spec :: Spec
spec = describe "Layers of the language part" $ do
  passes "language-memory-linear" "a linear attention layer alone, two passes with a memory that pauses" True
  passes "language-memory-normal" "the normal attention layer alone, two passes with a memory that pauses" True
  passes "language-memory" "four layers, three linear and one normal, two passes with a memory that pauses" True
