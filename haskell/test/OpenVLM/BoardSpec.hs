-- | The registers of the board, on the bus of openllm-clash: the processor writes a setting, starts one stage, and waits for the
-- finished bit. A stand-in for the chip stays busy for 20 cycles after each start.
module OpenVLM.BoardSpec (spec) where

import Clash.Prelude
import qualified Data.List as L
import Data.Maybe (catMaybes, isJust)
import OpenLLM.Board.Axi (LiteIn(..), LiteOut(..))
import OpenLLM.Board.MemoryPorts (PortErrors(..))
import OpenVLM.Board (pageCutter, windows)
import OpenVLM.Board.RegisterMap (Register(..), byteAddress, finishedBit, identification)
import OpenVLM.Board.Registers (Windows(..), encoderSetting, languageSetting, registers)
import qualified OpenVLM.Vision.Layers as Vision
import qualified OpenVLM.Language.Layers as Language
import OpenVLM.Memory (Address, Burst(..), Write(Write))
import Test.Hspec
import qualified Prelude as P

-- | What the processor does: write a register, read one, or wait a cycle.
data Access = Writing Int (BitVector 32) | Reading Int | Pause

-- | The bus signals of each access, cycle after cycle: an access stays two cycles, as AXI keeps it until it is taken, then 6
-- quiet ones.
busOf :: [Access] -> [LiteIn]
busOf = P.concatMap (\a -> one a : one a : P.replicate 6 quiet)
 where
  quiet = LiteIn 0 False 0 0 False True 0 False True
  one (Writing a v) = quiet { liteAwaddr = fromIntegral a, liteAwvalid = True, liteWdata = v, liteWstrb = maxBound, liteWvalid = True }
  one (Reading a) = quiet { liteAraddr = fromIntegral a, liteArvalid = True }
  one Pause = quiet

data Seen = Seen
  { readValues    :: [BitVector 32]
  , encoderStarts :: [Vision.Start]
  , languageStarts :: [Language.Start]
  , interrupts    :: [Bool]
  }

-- | The registers with a stand-in for the chip: each start makes its stage busy from the next cycle on, for 20 cycles.
run :: [Access] -> Seen
run = runWith (repeat (repeat Nothing))

runWith :: Language.Best -> [Access] -> Seen
runWith best accesses = Seen (catMaybes (P.map (\o -> if liteRvalid o then Just (liteRdata o) else Nothing) (rising answers)))
                    (catMaybes es) (catMaybes ls) finishes
 where
  n = 8 * P.length accesses + 48
  (answers, es, ls, finishes) = L.unzip4 (P.take n (sample @System (withClockResetEnable clockGen resetGen enableGen (standing best accesses))))
  -- A read answer stays until it is taken: count it once.
  rising os = [ o | (o, previous) <- P.zip os (LiteOut False False 0 False False 0 0 False : os), not (liteRvalid previous) ]

standing :: HiddenClockResetEnable System => Language.Best -> [Access] -> Signal System (LiteOut, Maybe Vision.Start, Maybe Language.Start, Bool)
standing best accesses = bundle (answer, encoderStart, languageStart, interrupt)
 where
  bus = fromList (busOf (Pause : accesses) P.++ P.repeat (P.last (busOf [Pause])))  -- the first cycle is the reset
  (answer, encoderStart, languageStart, _, interrupt) =
    registers bus vision language (pure False) (pure (PortErrors False False)) (pure best)
  busyFor :: Signal System (Maybe a) -> Signal System Bool
  busyFor s = let left = register (0 :: Unsigned 5) ((\x l -> if isJust x then 20 else if l > 0 then l - 1 else 0) <$> s <*> left) in (> 0) <$> left
  vision = (\b -> Vision.Progress (if b then Vision.StemRead else Vision.Idle) 0 0) <$> busyFor encoderStart
  language = (\b -> Language.Progress (if b then Language.Reading else Language.Idle) 0) <$> busyFor languageStart

place :: Register -> Int -> Int
place r k = byteAddress r + 4 * k

spec :: Spec
spec = pageCutterSpec >> windowsSpec >> registersSpec

registersSpec :: Spec
registersSpec = describe "Registers of the board" $ do
  it "identification and a setting read back" $ do
    let seen = run (Reading 0 : [ Writing (place EncoderStart k) (fromIntegral (100 + k)) | k <- [0 .. 13] ] P.++ [Reading (place EncoderStart 5)])
    readValues seen `shouldBe` [identification, 105]

  it "the windows of memory read back" $ do
    let seen = run [Writing (byteAddress Image) 0x58000, Writing (byteAddress Upper) 0x800000, Writing (byteAddress Window) 30542912
                   , Reading (byteAddress Image), Reading (byteAddress Upper), Reading (byteAddress Window)]
    readValues seen `shouldBe` [0x58000, 0x800000, 30542912]

  it "the encoder starts once with its setting, and the finished bit rises after it" $ do
    let setting = [ Writing (place EncoderStart k) (fromIntegral (4 * k + 1)) | k <- [0 .. 13] ]
        seen = run (setting P.++ [Writing (byteAddress Control) 1, Writing (byteAddress Control) 1, Reading (byteAddress Status)]
                    P.++ P.replicate 3 Pause P.++ [Reading (byteAddress Status), Writing (byteAddress Status) (bit finishedBit), Reading (byteAddress Status)])
    encoderStarts seen `shouldBe` [encoderSetting (map (\k -> fromIntegral (4 * k + 1)) (iterateI (+ 1) (0 :: Int)))]
    languageStarts seen `shouldBe` []
    -- busy while it works, then finished, then cleared
    readValues seen `shouldBe` [0x11, 0x02, 0x00]
    P.or (interrupts seen) `shouldBe` True

  it "the language decoder starts with its own setting" $ do
    let setting = [ Writing (place LanguageStart k) (fromIntegral (k + 7)) | k <- [0 .. 15] ]
        seen = run (setting P.++ [Writing (byteAddress Control) 2] P.++ P.replicate 4 Pause P.++ [Reading (byteAddress Status)])
    languageStarts seen `shouldBe` [languageSetting (map (\k -> fromIntegral (k + 7)) (iterateI (+ 1) (0 :: Int)))]
    encoderStarts seen `shouldBe` []

  it "a word of the 20 best: its row with the valid bit, then its value, 64 words for each position" $ do
    let best = replace (1 :: Int) (replace (2 :: Int) (Just (Language.Candidate 123456 (-5))) (repeat Nothing)) (repeat (repeat Nothing))
        word k = byteAddress Candidates + 4 * k
        seen = runWith best [Reading (word (64 + 4)), Reading (word (64 + 5)), Reading (word 4)]
    readValues seen `shouldBe` [0x80000000 + 123456, 0xFFFFFFFB, 0]

-- | Bursts held until accepted, through the cutter, to memory ports that accept two cycles of three: the pieces they take, and the
-- cycles in which a whole burst was accepted.
cut :: Address -> [Burst] -> ([Burst], Int)
cut end bursts = (catMaybes taken', P.length (P.filter id done))
 where
  samples = sampleN 400 (bundle (offered, accepts, whole) :: Signal System (Maybe Burst, Bool, Bool))
  -- The first sample is the cycle of the reset, in which nothing counts.
  (taken', done) = P.unzip [(if a then o else Nothing, w) | (o, a, w) <- P.drop 1 samples]
  (offered, whole, accepts) = withClockResetEnable clockGen resetGen enableGen $
    let index = register (0 :: Int) ((\i w -> if w then i + 1 else i) <$> index <*> wholeAccepted)
        cycle' = register (0 :: Int) ((+ 1) <$> cycle')
        portsAccept = (\c -> c `mod` 3 /= 1) <$> cycle'
        (o, wholeAccepted) = pageCutter (pure end) ((\i -> if i < P.length bursts then Just (bursts P.!! i) else Nothing) <$> index) portsAccept
    in (o, wholeAccepted, portsAccept)

beatsOf :: [Burst] -> [Integer]
beatsOf = P.concatMap (\(Burst a n) -> [toInteger a .. toInteger a + toInteger n - 1])

pageCutterSpec :: Spec
pageCutterSpec = describe "Bursts cut at pages of 4 KiB" $ do
  it "each piece stays within a page, the pieces bring the same beats in order, each burst is accepted once" $ do
    let bursts = [Burst 0 64, Burst 60 10, Burst 100 64, Burst 128 1, Burst 191 2, Burst 1000 37, Burst 4095 64, Burst 64 64]
        (pieces, accepted) = cut 0 bursts
    P.all (\(Burst a n) -> toInteger a `div` 64 == (toInteger a + toInteger n - 1) `div` 64) pieces `shouldBe` True
    beatsOf pieces `shouldBe` beatsOf bursts
    P.length pieces `shouldBe` 13
    accepted `shouldBe` P.length bursts
  it "a burst that crosses the end of the upper window is cut there too" $ do
    let bursts = [Burst 5000 40, Burst 5030 20, Burst 5056 8]
        (pieces, accepted) = cut 5040 bursts
    pieces `shouldBe` [Burst 5000 40, Burst 5030 10, Burst 5040 10, Burst 5056 8]
    accepted `shouldBe` 3
  it "counts the pages of the lower window from where it starts" $ do
    let (pieces, accepted) = cut 5040 [Burst 5100 30]
    pieces `shouldBe` [Burst 5100 4, Burst 5104 26]
    accepted `shouldBe` 1

windowsSpec :: Spec
windowsSpec = describe "The two windows of memory" $ do
  let places = Windows 0x58000 0x800000 1000
      one piece w ok = case sample (bundle (windows (pure places) (pure piece) (pure w) (pure ok :: Signal System Bool))) of
        first : _ -> first
        [] -> error "no sample"
      write = Just (Write 1500 maxBound 7)
  it "a burst of weights goes to the upper window, unchanged, and a write waits meanwhile" $ do
    let (page, moved, held, accepted) = one (Just (Burst 990 10)) write True
    (page, moved, held, accepted) `shouldBe` (0x800000, Just (Burst 990 10), Nothing, False)
  it "the rest goes to the lower window, counted from the end of the weights" $ do
    let (page, moved, held, accepted) = one (Just (Burst 1000 64)) write True
    (page, moved, held, accepted) `shouldBe` (0x58000, Just (Burst 0 64), Just (Write 500 maxBound 7), True)
  it "a write without a burst goes to the lower window" $ do
    let (page, _, held, accepted) = one Nothing write True
    (page, held, accepted) `shouldBe` (0x58000, Just (Write 500 maxBound 7), True)

