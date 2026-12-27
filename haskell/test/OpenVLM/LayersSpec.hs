-- | Runs the vision encoder on a memory with real weights and patches, and compares the memory afterwards with
-- python/encoder_memory.py. The two files are too large for the repository; `make chip35-encoder-integers ARGS=--steps` writes them.
module OpenVLM.LayersSpec (spec) where

import Clash.Prelude
import qualified Data.ByteString as B
import qualified Data.IntMap.Strict as M
import OpenVLM.Vision.Layers
import OpenVLM.Engine (Beat)
import OpenVLM.MemoryModel
import OpenVLM.Vectors
import System.Directory (doesFileExist)
import Debug.Trace (trace)
import Test.Hspec
import qualified Prelude as P

-- | The memory once the encoder is done, and the number of cycles; Nothing if they take more than the limit.
run :: Bool -> Int -> M.IntMap Beat -> Start -> Maybe (M.IntMap Beat, Int)
run pausing limit memoryImage setting = finish (P.zip3 [0 ..] (list progress) (list models))
 where
  (progress, Requests{..}) = withClockResetEnable clockGen resetGen enableGen (layers (fromList (Nothing : Nothing : Just setting : P.repeat Nothing)) memory)
  models = states (Model memoryImage [] [] 0 pausing) burst taken writeRequest
  memory = Memory (accepting <$> models) (offered <$> models) (acceptingWrite <$> models) (visible <$> models)
  finish ((i, p, m) : rest)
    | i > limit = trace ("      stopped in " P.++ show p) Nothing
    | i > 4 && step p == Idle = Just (contents m, i)
    | i `P.mod` 50000 == 0 = trace ("      cycle " P.++ show i P.++ ": " P.++ show p) (finish rest)
    | otherwise = finish rest
  finish [] = Nothing

-- | One memory image: its name, what it holds, and whether the memory pauses.
image :: String -> String -> Bool -> Spec
image name title pausing = do
  let path = "../data/results/" P.++ name
  present <- runIO (doesFileExist (path P.++ ".txt"))
  if not present then it title (pendingWith "make chip35-encoder-integers ARGS=--steps") else do
    text <- runIO (P.readFile (path P.++ ".txt"))
    initial <- runIO (beatsOf <$> B.readFile (path P.++ ".bin"))
    expected <- runIO (beatsOf <$> B.readFile (path P.++ "-after.bin"))
    let layout = P.concat (P.take 1 (cases text))
        value key = fromInteger (P.sum (field key layout)) :: Int
        address key = fromIntegral (value key)
        setting = Start (fromIntegral (value "patches")) (fromIntegral (value "layers")) (address "weights") (address "ends") (address "colours")
                        (address "positions") (address "hidden") (address "angles") (address "queries") (address "keys") (address "values")
                        (address "key_scales") (address "value_scales") (address "vectors")
        parts = [ ("hidden state", value "hidden", value "angles"), ("Q", value "queries", value "keys"), ("K", value "keys", value "values")
                , ("V", value "values", value "key_scales"), ("scales of K and V", value "key_scales", value "vectors")
                , ("image vectors", value "vectors", value "size") ]
    it title $ case run pausing 3000000 initial setting of
      Nothing -> expectationFailure "not done after 3 million cycles"
      Just (found, n) -> do
        B.writeFile (path P.++ "-found.bin") (bytesOf (value "size") found)   -- for looking at differences
        differences parts found expected `shouldBe` []
        P.putStrLn ("      " P.++ show n P.++ " cycles")

-- | Slow: minutes for each. `make hardware-test-layers` runs them, `make hardware-test` leaves them out.
spec :: Spec
spec = describe "Layers of the vision encoder" $ do
  image "encoder-ends" "start and end of 16 real patches, without layers, as Python computes them" False
  image "encoder-whole" "a whole encoder of two layers and 8 real patches, with a memory that pauses" True
