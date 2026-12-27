-- | Compares attention, together with the matrix engine, with the integers of python/encoder.py, in
-- haskell/test/vectors/attention.txt, and with the causal attention of python/language.py, in language-attention.txt.
module OpenVLM.AttentionSpec (spec) where

import Clash.Prelude
import qualified Clash.Prelude as C
import qualified Data.List as L
import Data.Maybe (mapMaybe)
import OpenVLM.Attention.Scores
import OpenVLM.Attention.Unit
import OpenVLM.Engine (Mode(..), Row(..), engine)
import qualified OpenVLM.Engine as Engine
import OpenVLM.Vectors
import Test.Hspec
import qualified Prelude as P

data Event
  = Beat HeadBeat                                            -- ^ waits until the unit is ready
  | Pause
  | Queries (Vec 4 QueryScale) [Vec 2 (Vec 128 (Signed 8))]  -- ^ scales, and what the engine reads for each block
  deriving (Generic, NFDataX)

-- | Everything the unit says until 450 cycles after the last event.
outputs :: HeadSize -> [Event] -> [Outputs]
outputs size events = P.map P.snd (P.takeWhile (not . P.fst) (sampleN @System 1000000 (withClockResetEnable clockGen resetGen enableGen harness)))
 where
  harness :: HiddenClockResetEnable System => Signal System (Bool, Outputs)
  harness = bundle (P.null <$> waiting, unit)
   where
    unit = attention (pure size) (fst <$> queries) beat (Engine.sums <$> sums)
    waiting = register (Pause : events P.++ P.replicate 450 Pause) (following <$> (ready <$> unit) <*> waiting)
    following r w = case w of
      Beat _ : _ | not r -> w
      _ : rest -> rest
      [] -> []
    beat = (\case { Beat b : _ -> Just b; _ -> Nothing }) <$> waiting
    queries = register (repeat (0, 0), []) ((\w old -> case w of { Queries s v : _ -> (s, v); _ -> old }) <$> waiting <*> queries)
    (request, sums) = engine (pure (Row KeyQuery 0 (if size == Elements64 then 1 else 4))) (keys <$> unit) stored (pure (repeat 9)) (pure (repeat 0))
    stored = delay (repeat (repeat (repeat 0))) ((\n (_, v) -> case P.drop (fromIntegral n) v of { p : _ -> map (:> repeat 99 :> Nil) p; [] -> repeat (repeat (repeat 1)) }) <$> request <*> queries)

-- | Queries, then all K, then all V of a head. Without them the next head would begin right after.
headEvents :: Int -> Case -> [Event]
headEvents size c = Queries (vec4 scalesOfQueries) [ (pair 0 1 n :> pair 2 3 n :> Nil) | n <- [0 .. size `div` 64 - 1] ] : list "k" P.++ list "v"
 where
  scalesOfQueries = P.zip (P.map fromInteger (field "qm" c)) (P.map fromInteger (field "qe" c))
  vec4 xs = P.foldr (\x v -> fst (shiftInAt0 v (x :> Nil))) (repeat (0, 0)) xs
  q = P.map (chunks 64) (chunks size (field "q" c))
  pair a b n = vec fromInteger ((q P.!! a) P.!! n P.++ (q P.!! b) P.!! n) :: Vec 128 (Signed 8)
  list name =
    [ Beat (HeadBeat (KeyScale (fromInteger m) (fromInteger e) (i == 0) (i == count - 1)) (beatOf xs))
    | (i, m, e, v) <- L.zip4 [0 ..] (field (name P.++ "m") c) (field (name P.++ "e") c) (chunks size (field name c)), xs <- chunks 64 v ]
   where count = P.length (field (name P.++ "m") c)
  beatOf xs = pack (reverse (vec fromInteger xs :: Vec 64 (Signed 8)))

resultsOf :: Int -> [Outputs] -> [Integer]
resultsOf size os = P.concatMap (P.concat . L.transpose) (chunks size [ P.map toInteger (C.toList v) | (_, v) <- mapMaybe results os ])

stalling :: [Event] -> [Event]
stalling es = P.concat (P.zipWith (\n e -> P.replicate n Pause P.++ [e]) (P.cycle [0, 2, 0, 0, 1, 5, 0, 0, 0, 0, 1]) es)

spec :: Spec
spec = parallel $ describe "Attention" $ do
  text <- runIO (P.readFile "test/vectors/attention.txt")
  let given name = case [ rest | (title, _) : rest <- cases text, title == "name " P.++ name ] of
        c : _ -> c
        []    -> P.error ("no case " P.++ name)
      sizeOf n = if n == (64 :: Int) then Elements64 else Elements256
      expected = P.concatMap (field "y")
  P.mapM_ (\(size, names) -> do
      let cs = P.map given names
          es = P.concatMap (headEvents size) cs
      it (show size P.++ " elements: heads right after each other: " P.++ L.intercalate ", " names) $ do
        let os = outputs (sizeOf size) es
        resultsOf size os `shouldMatch` expected cs
        [ toInteger i | (i, _) <- mapMaybe results os ] `shouldMatch` P.concat (P.replicate (P.length cs) [0 .. toInteger size - 1])
      it (show size P.++ " elements: the same from a memory that stalls") $
        resultsOf size (outputs (sizeOf size) (stalling es)) `shouldMatch` expected cs)
    [ (64, ["64 ordinary", "64 short", "64 one winner", "64 equal", "64 largest", "64 short", "64 tiny"])
    , (256, ["256 ordinary", "256 short", "256 one winner", "256 equal", "256 largest", "256 short", "256 tiny"]) ]
  it "64 elements: a head of the real model, 1,024 patches, twice, in 2,076 cycles each" $ do
    let c = given "real head"
        os = outputs Elements64 (headEvents 64 c P.++ headEvents 64 c)
        ends = [ i | (i, o) <- P.zip [0 :: Int ..] os, Just (63, _) <- [results o] ]
    resultsOf 64 os `shouldMatch` expected [c, c]
    P.zipWith (-) (P.drop 1 ends) ends `shouldBe` [2076]
  -- Causal attention of the language decoder: one round for the four query heads of one position, with K and V up to that position.
  causal <- runIO (P.readFile "test/vectors/language-attention.txt")
  let rounds = cases causal
      title = P.concatMap P.fst . P.take 1
  it ("256 elements, causal: one round per position, any number of positions: " P.++ L.intercalate ", " (P.map (P.drop 5 . title) rounds)) $
    resultsOf 256 (outputs Elements256 (P.concatMap (headEvents 256) rounds)) `shouldMatch` expected rounds
  it "256 elements, causal: the same from a memory that stalls" $
    resultsOf 256 (outputs Elements256 (stalling (P.concatMap (headEvents 256) rounds))) `shouldMatch` expected rounds
  it "64 elements: 4,120 positions, more than one memory holds" $ do
    let c = given "64 repeated"
        longer (name, xs) = (name, if P.take 1 name `P.elem` ["k", "v"] then P.concat (P.replicate 103 xs) else xs)
    resultsOf 64 (outputs Elements64 (headEvents 64 (P.map longer c))) `shouldMatch` expected [c]
