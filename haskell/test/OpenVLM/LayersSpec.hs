-- | Runs the image encoder on a memory with real weights and patches, and compares the memory afterwards with
-- python/encoder_memory.py. The two files are too large for the repository; `make chip35-encoder-integers ARGS=--steps` writes them.
module OpenVLM.LayersSpec (spec) where

import Clash.Prelude
import Clash.Signal.Internal (Signal((:-)))
import qualified Data.ByteString as B
import qualified Data.IntMap.Strict as M
import OpenVLM.Encoder.Layers
import OpenVLM.Engine (Beat)
import OpenVLM.Vectors
import System.Directory (doesFileExist)
import Debug.Trace (trace)
import Test.Hspec
import qualified Prelude as P

-- | A memory that answers late, and with pauses if asked to. Writes become visible some cycles after they are accepted.
data Model = Model
  { contents :: M.IntMap Beat
  , coming   :: [(Int, Int)]        -- ^ cycle from which a beat may come, and its address
  , landing  :: [(Int, Write)]      -- ^ accepted writes, and when they become visible
  , cycles   :: Int
  , pauses   :: Bool
  }

delay', settle :: Int
delay' = 100
settle = 60

offered :: Model -> Maybe Beat
offered m = case coming m of
  (t, a) : _ | t <= cycles m && not (pauses m && cycles m `P.mod` 7 == 3) -> Just (M.findWithDefault 0 a (contents m))
  _ -> Nothing

accepting, acceptingWrite, visible :: Model -> Bool
accepting m = P.length (coming m) < 512 && not (pauses m && cycles m `P.mod` 11 == 5)
acceptingWrite m = not (pauses m && cycles m `P.mod` 5 /= 0)
visible m = P.null (landing m)

advance :: Model -> Maybe Burst -> Bool -> Maybe Write -> Model
advance m b t w = m { contents = landed, coming = queued, landing = waiting', cycles = cycles m + 1 }
 where
  now = cycles m
  queued = (if t then P.drop 1 else id) (coming m) P.++ case b of
    Just (Burst a n) | accepting m -> [ (now + delay', fromIntegral a + i) | i <- [0 .. fromIntegral n - 1] ]
    _ -> []
  waiting = landing m P.++ [ (now + settle, x) | Just x <- [w], acceptingWrite m ]
  (due, waiting') = P.span ((<= now) . P.fst) waiting
  landed = P.foldl (\c (_, x) -> M.alter (Just . merged x . maybe 0 id) (fromIntegral (place x)) c) (contents m) due
  merged (Write _ mask new) old = P.foldl (\v i -> if testBit mask i then (v .&. complement (byte i)) .|. (new .&. byte i) else v) old [0 .. 63]
  byte i = 255 `shiftL` (8 * i) :: Beat

states :: Model -> Signal System (Maybe Burst) -> Signal System Bool -> Signal System (Maybe Write) -> Signal System Model
states m ~(b :- bs) ~(t :- ts) ~(w :- ws) = m :- states (advance m b t w) bs ts ws

list :: Signal dom a -> [a]
list (x :- xs) = x : list xs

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

beatsOf :: B.ByteString -> M.IntMap Beat
beatsOf bytes = M.fromList [ (i, fromInteger (P.foldr (\x acc -> acc * 256 + toInteger x) 0 (B.unpack (B.take 64 (B.drop (64 * i) bytes)))))
                           | i <- [0 .. B.length bytes `P.div` 64 - 1], B.any (/= 0) (B.take 64 (B.drop (64 * i) bytes)) ]

-- | The memory as bytes, as python/encoder_memory.py writes it.
bytesOf :: Int -> M.IntMap Beat -> B.ByteString
bytesOf size m = B.pack [ fromIntegral ((toInteger (M.findWithDefault 0 i m) `P.div` (256 P.^ j)) `P.mod` 256) | i <- [0 .. size - 1], j <- [0 .. 63 :: Int] ]

-- | For each part of the memory: how many beats differ, and the first of them.
differences :: [(String, Int, Int)] -> M.IntMap Beat -> M.IntMap Beat -> [(String, Int, Int)]
differences parts found wanted =
  [ (name, P.length wrong, P.minimum wrong) | (name, a, b) <- parts
  , let wrong = [ i | i <- [a .. b - 1], M.findWithDefault 0 i found /= M.findWithDefault 0 i wanted ], not (P.null wrong) ]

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
spec = describe "Layers of the image encoder" $ do
  image "encoder-ends" "start and end of 16 real patches, without layers, as Python computes them" False
  image "encoder-whole" "a whole encoder of two layers and 8 real patches, with a memory that pauses" True
