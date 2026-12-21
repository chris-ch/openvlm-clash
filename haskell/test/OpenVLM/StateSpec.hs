-- | Compares the state unit with the integers of python/state.py, in haskell/test/vectors/state.txt.
module OpenVLM.StateSpec (spec) where

import Clash.Prelude hiding (fromList)
import qualified Clash.Prelude as C
import qualified Data.List as L
import Data.Maybe (catMaybes, fromMaybe)
import OpenVLM.State.Format
import OpenVLM.State.Unit
import Test.Hspec
import qualified Prelude as P

type Case = [(String, [Integer])]

cases :: String -> [Case]
cases = P.map (P.map parsed) . blocks . P.lines
 where
  parsed l = let (name, rest) = P.break (== ':') l in (name, P.map P.read (P.words (P.drop 1 rest)))
  blocks ls = case P.dropWhile P.null ls of
    []  -> []
    ls' -> let (b, rest) = P.break P.null ls' in b : blocks rest

field :: String -> Case -> [Integer]
field name = fromMaybe (P.error ("no field " P.++ name)) . P.lookup name

chunks :: Int -> [a] -> [[a]]
chunks _ [] = []
chunks n xs = let (a, b) = P.splitAt n xs in a : chunks n b

vec :: KnownNat n => (Integer -> a) -> [Integer] -> Vec n a
vec f xs = P.foldr (\x v -> fst (shiftInAt0 v (f x :> Nil))) (repeat (f 0)) xs

quiet :: Inputs
quiet = Inputs Nothing Nothing Nothing Nothing Nothing Nothing (0, 0, 0)

-- | What happens in one cycle, or a wait until the unit is ready.
data Event = Cycle Inputs | UntilReady
  deriving (Generic, NFDataX)

emptyTable :: Slot -> [Event]
emptyTable s =
  [ Cycle quiet { stateWrite = Just (s, g, r, repeat 0), rowWrite = if g == 0 then Just ((s, r), RowScale 47 0) else Nothing }
  | g <- [0 .. 3], r <- [0 .. 127] ]

-- | Up to four tokens in one pass, starting with the given one.
pass :: Case -> Slot -> Side -> Int -> Int -> [Event]
pass c s side first count =
  [ Cycle quiet { vectorWrite = Just (VectorWrite (side, t, fromIntegral r) (fromInteger k) (fromInteger q)) }
  | (t, i) <- places, (r, k, q) <- L.zip3 [0 :: Int ..] (part 128 "k" i) (part 128 "q" i) ]
  P.++
  [ Cycle quiet { valueWrite = Just (ValueWrite (side, t, fromIntegral n) (vec fromInteger v)) }
  | (t, i) <- places, (n, v) <- P.zip [0 :: Int ..] (chunks 4 (part 128 "v" i)) ]
  P.++
  [ Cycle quiet { scalesWrite = Just ((side, t), TokenScales (factor "a" i) (factor "b" i) (factor "n" i) (P.sum (P.map fromInteger (part 1 "d" i)))) }
  | (t, i) <- places ]
  P.++ [ UntilReady, Cycle quiet { command = Just (Command s side (fromIntegral (count - 1))) } ]
 where
  places = [ (fromIntegral n, first + n) | n <- [0 .. count - 1] ] :: [(Token, Int)]
  part n name i = P.take n (P.drop (n * i) (field name c))
  factor name i = case part 2 name i of
    [m, e] -> Factor (fromInteger m) (fromInteger e)
    _      -> P.error "a factor has two numbers"

-- | Passes of the given sizes, alternating between the two sides.
passes :: Case -> Slot -> [Int] -> [Event]
passes c s sizes = P.concat [ pass c s side first n | (side, first, n) <- L.zip3 (P.cycle [0, 1]) (P.scanl (+) 0 sizes) sizes ]

-- | A command for another bank, so that the first one can be read, then all values.
unloading :: Slot -> [Event]
unloading s = Cycle quiet { command = Just (Command (s `xor` 8) 0 0) } : P.replicate 3 (Cycle quiet)
  P.++ [ Cycle quiet { fetchPlace = (s, g, r) } | g <- [0 .. 3], r <- [0 .. 127] ] P.++ P.replicate 6 (Cycle quiet)

-- | Everything the unit says until all events are over and it is ready again.
outputs :: [Event] -> [Outputs]
outputs events = P.map P.snd (P.takeWhile (not . P.fst) (sampleN @System 1000000 (withClockResetEnable clockGen resetGen enableGen harness)))
 where
  harness :: HiddenClockResetEnable System => Signal System (Bool, Outputs)
  harness = bundle (P.null <$> waiting, unit)
   where
    unit = stateUnit input
    waiting = register events (following <$> (ready <$> unit) <*> waiting)
    following r w = case w of
      UntilReady : rest | r -> rest
                        | otherwise -> w
      _ : rest -> rest
      [] -> []
    input = (\case { Cycle i : _ -> i; _ -> quiet }) <$> waiting

results :: [Outputs] -> [Integer]
results os = [ toInteger x | (_, v) <- catMaybes (P.map result os), x <- C.toList v ]

-- | Which steps of the simulation carry the fetched rows: the last 512 requests, 4 cycles later.
rowsOf :: [Outputs] -> [([Integer], RowScale)]
rowsOf os = [ (P.map toInteger (C.toList v), scale) | (v, scale) <- P.map fetched (P.take 512 (P.drop (P.length os - 514) os)) ]

-- | Load the other bank again and again, while the unit works.
disturbed :: Slot -> [Event] -> [Event]
disturbed s events = P.zipWith3 both events (P.cycle [0 .. 3]) (P.cycle [0 .. 127])
 where
  both (Cycle i) g r = Cycle i { stateWrite = Just (s `xor` 8, g, r, repeat 4321), rowWrite = Just ((s `xor` 8, r), RowScale 7 13) }
  both e _ _ = e

-- | Only the first differences: place, found, expected. Whole lists would take minutes to print.
shouldMatch :: [Integer] -> [Integer] -> Expectation
shouldMatch found expected = do
  P.length found `shouldBe` P.length expected
  P.take 3 [ d | d@(_, a, b) <- L.zip3 [0 :: Int ..] found expected, a /= b ] `shouldBe` []

check :: Case -> Slot -> [Int] -> Expectation
check c s sizes = do
  let working = disturbed s (passes c s sizes P.++ [Cycle quiet | _ <- [1 :: Int .. 5000]])
      os = outputs (emptyTable s P.++ working P.++ [UntilReady] P.++ unloading s)
      rows = rowsOf os
      byRow = P.concat (L.transpose (chunks 128 (P.map P.fst rows)))
  (results os) `shouldMatch` field "results" c
  (P.map (toInteger . power . P.snd) (P.take 128 rows)) `shouldMatch` field "e" c
  (P.map (toInteger . extent . P.snd) (P.take 128 rows)) `shouldMatch` field "length" c
  (P.concat byRow) `shouldMatch` field "m" c

spec :: Spec
spec = parallel $ describe "State unit" $ do
  text <- runIO (P.readFile "test/vectors/state.txt")
  it "takes 4,055 cycles for four tokens, 1,622 for one" $ do
    c : _ <- pure (cases text)
    let busy n = P.length (P.filter (not . ready) (outputs (emptyTable 0 P.++ pass c 0 0 0 n P.++ [Cycle quiet, UntilReady])))
    (busy 4, busy 1) `shouldBe` (4055, 1622)
  P.mapM_ (\(name, slot, c) -> do
      let n = P.length (field "d" c)
      it (name P.++ ": results and state are those of the Python integers, four tokens per pass") $
        check c slot (P.takeWhile (> 0) [ min 4 (n - first) | first <- [0, 4 ..] ])
      it (name P.++ ": the same in passes of 1, 2 and 3 tokens") $
        check c (slot + 8) (P.takeWhile (> 0) (P.zipWith (\size first -> min size (n - first)) (P.cycle [1, 2, 3]) (P.scanl (+) 0 (P.cycle [1, 2, 3])))))
    (L.zip3 ["ordinary", "large", "small", "changing", "extreme", "zeros", "fading", "real"] [0 ..] (cases text))
