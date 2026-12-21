-- | Compares the vector unit of the image encoder with the integers of python/encoder.py, in
-- haskell/test/vectors/encoder.txt.
module OpenVLM.EncoderSpec (spec) where

import Clash.Prelude
import qualified Clash.Prelude as C
import qualified Data.List as L
import Data.Maybe (catMaybes, mapMaybe)
import OpenVLM.Encoder.VectorUnit
import OpenVLM.Vectors
import Test.Hspec
import qualified Prelude as P

-- | What happens in one cycle, or a wait until the unit is ready.
data Event = Cycle (Maybe Group) | UntilReady
  deriving (Generic, NFDataX)

-- | Everything the unit says until 40 cycles after the last event.
outputs :: [Event] -> [Outputs]
outputs events = P.map P.snd (P.takeWhile (not . P.fst) (sampleN @System 1000000 (withClockResetEnable clockGen resetGen enableGen harness)))
 where
  harness :: HiddenClockResetEnable System => Signal System (Bool, Outputs)
  harness = bundle (P.null <$> waiting, unit)
   where
    unit = vectorUnit input
    -- The first cycle of the simulation is the reset.
    waiting = register (P.replicate 2 (Cycle Nothing) P.++ events P.++ P.replicate 40 (Cycle Nothing)) (following <$> (ready <$> unit) <*> waiting)
    following r w = case w of
      UntilReady : rest | r -> rest
                        | otherwise -> w
      _ : rest -> rest
      [] -> []
    input = (\case { Cycle g : _ -> g; _ -> Nothing }) <$> waiting

resultsOf :: [Outputs] -> [Integer]
resultsOf os = [ toInteger x | (v, _) <- mapMaybe results os, x <- C.toList v ]

four :: [Integer] -> Vec 4 (Signed 32)
four = vec fromInteger

-- | One vector, four values per group. The rest of each group is meaningless for its operation, so it gets numbers that would
-- show in the results.
vector :: Operation -> [Integer] -> [Integer] -> [Integer] -> Integer -> [Event]
vector o x y b m =
  [ Cycle (Just (Group o (four v) (four w) (four c) (fromInteger m) (i == count - 1)))
  | (i, v, w, c) <- L.zip4 [0 ..] (chunks 4 x) (chunks 4 y) (chunks 4 b) ]
 where count = (P.length x + 3) `div` 4

junk :: [Integer]
junk = P.cycle [7654321, -1234567, 1999999, -8888888, 31]

data Vector = Vector { a, b', total, wanted :: [Integer], average :: Integer }

vectorsOf :: Case -> [Vector]
vectorsOf c = [ Vector p q s n m | (p, q, s, n, m) <- L.zip5 (part "first") (part "second") (part "sum") (part "normalised") (field "mean" c) ]
 where part name = chunks 1024 (field name c)

-- | Insert another group after each one.
mixed :: [Event] -> [Event] -> [Event]
mixed (x : xs) (y : ys) = x : y : mixed xs ys
mixed xs ys = xs P.++ ys

spec :: Spec
spec = parallel $ describe "Vector unit of the image encoder" $ do
  text <- runIO (P.readFile "test/vectors/encoder.txt")
  let given name = case [ rest | (title, _) : rest <- cases text, title == "name " P.++ name ] of
        c : _ -> c
        []    -> P.error ("no case " P.++ name)
  P.mapM_ (\name -> do
      let c = given name
          measured v = vector Measurement (total v) junk junk (average v)
          normalised v = vector Normalisation (total v) (field "weight" c) (field "bias" c) (average v)
      it (name P.++ ": sums and their means") $ do
        let os = outputs (P.concat [ vector Addition (a v) (b' v) junk 999999 | v <- vectorsOf c ])
        resultsOf os `shouldMatch` field "sum" c
        P.map toInteger (mapMaybe mean os) `shouldMatch` field "mean" c
        P.length (P.filter P.snd (mapMaybe results os)) `shouldBe` P.length (vectorsOf c)
      it (name P.++ ": LayerNorm, one vector right after the other") $
        resultsOf (outputs (P.concat [ measured v P.++ [UntilReady] P.++ normalised v | v <- vectorsOf c ])) `shouldMatch` field "normalised" c
      it (name P.++ ": LayerNorm with other work in between") $ do
        -- Sums of the next vector while this one is measured, and GELU while it is normalised.
        let g = given "gelu"
            curve = vector Gelu (P.take 1024 (field "x" g)) junk junk 5
            os = outputs (P.concat [ mixed (measured v) (vector Addition (a v) (b' v) junk 1) P.++ [UntilReady] P.++ mixed (normalised v) curve | v <- vectorsOf c ])
            expected v = total v P.++ P.concat (P.zipWith (P.++) (chunks 4 (wanted v)) (chunks 4 (P.take 1024 (field "y" g))))
        resultsOf os `shouldMatch` P.concatMap expected (vectorsOf c)
        P.map toInteger (mapMaybe mean os) `shouldMatch` field "mean" c)
    ["ordinary", "extreme", "real"]
  P.mapM_ (\name -> it (name P.++ ": every step of the table") $
      resultsOf (outputs (vector Gelu (field "x" (given name)) junk junk 77)) `shouldMatch` field "y" (given name))
    ["gelu", "real gelu"]
  it "rotation of Q and K, heads of 64" $ do
    let c = given "rotation"
        pairs xs = let (p, q) = P.splitAt 32 xs in P.concat [ [x, y] | (x, y) <- P.zip p q ]
        angles = P.concat [ [x, y] | (x, y) <- P.zip (field "cos" c) (field "sin" c) ]
        os = outputs (P.concat [ vector Rotation (pairs h) angles junk 77 | h <- chunks 64 (field "x" c) ])
    resultsOf os `shouldMatch` P.concatMap pairs (chunks 64 (field "y" c))
  it "takes 23 cycles for a result, and 4 more for the mean" $ do
    let os = outputs (vector Addition (P.replicate 1024 1) (P.replicate 1024 1) junk 0)
        at f = P.minimum [ i | (i, o) <- P.zip [0 :: Int ..] os, f o ]
        firstResult = at (\o -> case results o of { Just _ -> True; _ -> False })
        lastResult = P.last [ i | (i, o) <- P.zip [0 ..] os, Just (_, True) <- [results o] ]
        meanAt = P.last (catMaybes [ i <$ mean o | (i, o) <- P.zip [0 ..] os ])
    -- Two empty cycles and the one of the reset come first.
    (firstResult, lastResult - firstResult, meanAt - lastResult) `shouldBe` (23 + 3, 255, 4)
