-- | Compares the new blocks of the language decoder, the short convolution and the gates, with the integers of
-- python/language.py, in haskell/test/vectors/language-blocks.txt.
module OpenVLM.LanguageSpec (spec) where

import Clash.Prelude
import qualified Clash.Prelude as C
import qualified Data.List as L
import Data.Maybe (catMaybes)
import OpenVLM.Language.Convolution
import OpenVLM.Language.Gates
import OpenVLM.State.Format (Factor(..), TokenScales(..))
import OpenVLM.Vectors
import Test.Hspec
import qualified Prelude as P

-- | All results of a block, for inputs one per cycle or with pauses.
run :: (NFDataX a, NFDataX b) => (Signal System (Maybe a) -> Signal System (Maybe b)) -> [Maybe a] -> [b]
run block inputs = catMaybes (sampleN @System (P.length inputs + 60) (block input))
 where input = fromList (Nothing : inputs P.++ P.repeat Nothing)  -- the first cycle is the reset

convolving :: Signal System (Maybe Window) -> Signal System (Maybe (Vec 4 (Signed 32)))
convolving = withClockResetEnable clockGen resetGen enableGen convolution

gating :: Signal System (Maybe Head) -> Signal System (Maybe TokenScales)
gating = withClockResetEnable clockGen resetGen enableGen gates

stalling :: [Maybe a] -> [Maybe a]
stalling = P.concat . P.zipWith (\n x -> P.replicate n Nothing P.++ [x]) (P.cycle [0, 0, 1, 0, 3, 0, 0, 2, 0])

spec :: Spec
spec = parallel $ describe "Language blocks" $ do
  text <- runIO (P.readFile "test/vectors/language-blocks.txt")
  let given name = case [ c | c <- cases text, P.take 1 c == [("name " P.++ name, [0])] ] of
        c : _ -> c
        []    -> P.error ("no case " P.++ name)

  let convolutionCase = given "convolution"
      four xs = case xs of { [a, b, c, d] -> a :> b :> c :> d :> Nil; _ -> P.error "not four" }
      windows = [ Just (Window (four (P.map (vec fromInteger) vs)) (four (P.map (vec fromInteger) ws)))
                | (vs, ws) <- P.zip (chunks 4 (chunks 4 (field "window" convolutionCase))) (chunks 4 (chunks 4 (field "weights" convolutionCase))) ]
      convolved inputs = [ toInteger y | v <- run convolving inputs, y <- C.toList v ]
  it "short convolution: four channels per cycle" $ convolved windows `shouldMatch` field "y" convolutionCase
  it "short convolution: with pauses" $ convolved (stalling windows) `shouldMatch` field "y" convolutionCase

  let g = given "gates"
      heads = [ Just (Head (fromInteger b) (fromInteger s) (fromInteger m, fromInteger e) (fromInteger vm, fromInteger ve) (fromInteger q) (fromInteger k))
              | [b, s, m, e, vm, ve, q, k] <- L.transpose (P.map (`field` g) ["beta", "speed", "rm", "re", "vm", "ve", "qs", "ks"]) ]
      factor f = (toInteger (mantissa f), toInteger (scaling f))
      check inputs = do
        let found = run gating inputs
            wanted name = P.zip (field (name P.++ "0") g) (field (name P.++ "1") g)
        P.length found `shouldBe` P.length heads
        P.map (toInteger . decay) found `shouldMatch` field "d" g
        P.take 3 [ (i, f, w) | (i, f, w) <- P.zip3 [0 :: Int ..] (P.map (factor . valueFactor) found) (wanted "a"), f /= w ] `shouldBe` []
        P.take 3 [ (i, f, w) | (i, f, w) <- P.zip3 [0 :: Int ..] (P.map (factor . sumFactor) found) (wanted "b"), f /= w ] `shouldBe` []
        P.take 3 [ (i, f, w) | (i, f, w) <- P.zip3 [0 :: Int ..] (P.map (factor . outputFactor) found) (wanted "n"), f /= w ] `shouldBe` []
  it "gates: decay and the factors a, b, n, one head per cycle" $ check heads
  it "gates: with pauses" $ check (stalling heads)
