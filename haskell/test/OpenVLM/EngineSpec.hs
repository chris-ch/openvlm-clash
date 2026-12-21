-- | Compares the matrix engine with the integers of python/encoder.py, in haskell/test/vectors/encoder.txt.
module OpenVLM.EngineSpec (spec) where

import Clash.Prelude
import qualified Clash.Prelude as C
import qualified Data.List as L
import Data.Maybe (mapMaybe)
import OpenVLM.Engine
import OpenVLM.Vectors
import Test.Hspec
import qualified Prelude as P

-- | Vectors by block, as their memories would hold them.
type Stored = [(Vectors, Vec 4 (Unsigned 16))]

simulated :: Row -> Vec 4 (Unsigned 6) -> Stored -> [Maybe Beat] -> [Results]
simulated row amounts stored beats = sampleN @System (P.length input) (withClockResetEnable clockGen resetGen enableGen harness)
 where
  input = Nothing : Nothing : beats P.++ P.replicate 30 Nothing
  harness :: HiddenClockResetEnable System => Signal System Results
  harness = results
   where
    (request, results) = engine (pure row) (fromList input) (fst <$> answer) (snd <$> answer) (pure amounts)
    answer = delay nothing ((\n -> P.foldr const nothing (P.drop (fromIntegral n) stored)) <$> request)
    nothing = (repeat (repeat (repeat 55)), repeat 555)

-- | Rows with gaps between the beats, as from a memory that stalls.
stalling :: [Integer] -> [Maybe Beat]
stalling = P.concat . P.zipWith (\n b -> P.replicate n Nothing P.++ [Just (fromInteger b)]) (P.cycle [0, 3, 0, 0, 1, 0, 7, 0, 0, 0, 2])

product' :: Case -> ([Integer] -> [Maybe Beat]) -> [Results]
product' c arrival = simulated (Row Weights (fromIntegral scales) (fromIntegral blocks)) (vec fromInteger (field "amount" c)) stored (arrival (field "beats" c))
 where
  columns = fromInteger (P.sum (field "columns" c)) :: Int
  blocks = columns `div` 128
  scales = (blocks * 4 + 4 + 63) `div` 64
  q = P.map (chunks 128) (chunks columns (field "q" c))
  m = chunks blocks (field "m" c)
  stored = [ (unconcat d2 (vecOf (P.map (vec fromInteger . (P.!! n)) q)), vec fromInteger (P.map (P.!! n) m)) | n <- [0 .. blocks - 1] ]
  vecOf vs = P.foldr (\v rest -> fst (shiftInAt0 rest (v :> Nil))) (repeat (repeat 0)) vs :: Vec 4 (Vec 128 (Signed 8))

-- | Four queries of the same head.
scores :: Case -> Int -> [Results]
scores c size = simulated (Row KeyQuery 0 (fromIntegral (size `div` 64))) (repeat 0) stored (P.map (Just . fromInteger) (field "beats" c))
 where
  q = P.map (chunks 64) (chunks size (field "q" c))
  -- The second vector of each pair and the mantissas must not matter.
  stored = [ ((pair 0 1 n :> repeat 99 :> Nil) :> (pair 2 3 n :> repeat (-77) :> Nil) :> Nil, repeat 4321) | n <- [0 .. size `div` 64 - 1] ]
  pair a b n = vec fromInteger ((q P.!! a) P.!! n P.++ (q P.!! b) P.!! n) :: Vec 128 (Signed 8)

numbers :: KnownNat n => (Results -> Maybe (Vec 4 (Signed n))) -> [Results] -> [Integer]
numbers part rs = [ toInteger x | v <- mapMaybe part rs, x <- C.toList v ]

spec :: Spec
spec = parallel $ describe "Matrix engine" $ do
  text <- runIO (P.readFile "test/vectors/encoder.txt")
  let given name = case [ rest | (title, _) : rest <- cases text, title == "name " P.++ name ] of
        c : _ -> c
        []    -> P.error ("no case " P.++ name)
  P.mapM_ (\name -> it (name P.++ ": rows without a pause, and from a memory that stalls") $ do
      let c = given name
          steady = product' c (P.map (Just . fromInteger))
      numbers outputs steady `shouldMatch` field "y" c
      numbers sums steady `shouldBe` []
      numbers outputs (product' c stalling) `shouldMatch` field "y" c)
    ["256 columns", "768 columns", "1536 columns", "4096 columns", "9216 columns", "largest", "real matrix"]
  P.mapM_ (\size -> it ("Q times K for heads of " P.++ show size) $ do
      let c = given ("heads of " P.++ show size)
          found = scores c size
      numbers sums found `shouldMatch` field "y" c
      numbers outputs found `shouldBe` [])
    [64, 256]
  it "takes 16 cycles for a sum, 21 for an output" $ do
    let c = given "256 columns"
        firstOf rs = P.take 1 [ i | (i, Just _) <- L.zip [0 :: Int ..] rs ]
        rowBeats = 3
    -- Two empty cycles come first.
    firstOf (P.map outputs (product' c (P.map (Just . fromInteger)))) `shouldBe` [2 + rowBeats - 1 + 21]
    firstOf (P.map sums (scores (given "heads of 64") 64)) `shouldBe` [2 + 16]
