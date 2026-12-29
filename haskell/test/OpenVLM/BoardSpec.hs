-- | The registers of the board, on its register bus: the processor writes a setting, starts one stage, and waits for the
-- finished bit. A stand-in for the chip stays busy for 20 cycles after each start.
module OpenVLM.BoardSpec (spec) where

import Clash.Prelude
import qualified Data.List as L
import Data.Maybe (catMaybes, isJust)
import OpenVLM.Board.Axi (LiteIn(..), LiteOut(..))
import OpenVLM.Board.MemoryPorts (PortErrors(..))
import OpenVLM.Board.RegisterMap (Register(..), byteAddress, finishedBit, identification)
import OpenVLM.Board.Registers (encoderSetting, languageSetting, registers)
import qualified OpenVLM.Vision.Layers as Vision
import qualified OpenVLM.Language.Layers as Language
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
spec = registersSpec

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
