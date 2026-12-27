-- | Runs passes of the language decoder on a memory with real weights, and compares the memory afterwards with
-- python/language_memory.py. The memory images are too large for the repository; `make chip35-language-memory` writes them.
module OpenVLM.LanguageLayersSpec (spec) where

import Clash.Prelude
import qualified Data.ByteString as B
import qualified Data.IntMap.Strict as M
import qualified Data.List as L
import Data.Maybe (catMaybes)
import Debug.Trace (trace)
import OpenVLM.Engine (Beat)
import OpenVLM.Language.Layers
import OpenVLM.Memory (Memory(..), Requests(..))
import OpenVLM.MemoryModel
import OpenVLM.Vectors
import System.Directory (doesFileExist)
import Test.Hspec
import qualified Prelude as P

-- | The memory once the pass is done, the best words of each position (word, value), and the number of cycles; Nothing if they
-- take more than the limit.
run :: Bool -> Int -> M.IntMap Beat -> Start -> Maybe (M.IntMap Beat, [[(Int, Int)]], Int)
run pausing limit memoryImage setting = finish (L.zip4 [0 ..] (list progress) (list models) (list best))
 where
  (progress, Requests{..}, best) = withClockResetEnable clockGen resetGen enableGen (layers (fromList (Nothing : Nothing : Just setting : P.repeat Nothing)) memory)
  models = states (Model memoryImage [] [] 0 pausing) burst taken writeRequest
  memory = Memory (accepting <$> models) (offered <$> models) (acceptingWrite <$> models) (visible <$> models)
  finish ((i, p, m, b) : rest)
    | i > limit = trace ("      stopped in " P.++ show p) Nothing
    | i > 4 && step p == Idle = Just (contents m, P.take (fromIntegral (count setting)) (P.map listed (toList b)), i)
    | i `P.mod` 200000 == 0 = trace ("      cycle " P.++ show i P.++ ": " P.++ show p) (finish rest)
    | otherwise = finish rest
  finish [] = Nothing
  listed = P.map (\c -> (fromIntegral (token c), fromIntegral (logit c))) . catMaybes . toList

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
                            (address "words") (fromIntegral (value "word_count"))
        -- The best words of each position of the pass, 20 lines each: word and value.
        bestOf file = do
          there <- doesFileExist (path P.++ file)
          if not there then pure Nothing else do
            numbers <- P.map (P.map P.read . P.words) . P.lines <$> P.readFile (path P.++ file)
            pure (Just (chunks 20 [ (w, v) | [w, v] <- numbers ]))
        check from to bestFile start = do
          let dump = "../temp/" P.++ name P.++ "-after-" P.++ to
          initial <- beatsOf <$> B.readFile (path P.++ from)
          expected <- beatsOf <$> B.readFile (path P.++ to)
          wanted <- bestOf bestFile
          case run pausing 9000000 initial start of
            Nothing -> expectationFailure "not done after 9 million cycles"
            Just (found, words', n) -> do
              let wrong = differences parts found expected
              if P.null wrong then pure () else B.writeFile dump (bytesOf (value "size") found)
              wrong `shouldBe` []
              case wanted of
                Just w | value "word_count" > 0 -> words' `shouldBe` w
                _ -> pure ()
              P.putStrLn ("      " P.++ show n P.++ " cycles")
    it (title P.++ ": positions 0 to " P.++ show (firstPass - 1)) $
      check "before.bin" "after-first.bin" "best-first.txt" (setting (0 :: Int) firstPass)
    it (title P.++ ": positions " P.++ show firstPass P.++ " to " P.++ show (positions - 1)) $
      check "after-first.bin" "after-second.bin" "best-second.txt" (setting firstPass (positions - firstPass))

-- | Slow: minutes for each. `make hardware-test-language` runs them, `make hardware-test` leaves them out.
spec :: Spec
spec = describe "Layers of the language decoder" $ do
  passes "language-memory-linear" "a linear attention layer alone, two passes with a memory that pauses" True
  passes "language-memory-normal" "the normal attention layer alone, two passes with a memory that pauses" True
  passes "language-memory" "four layers, three linear and one normal, two passes with a memory that pauses" True
