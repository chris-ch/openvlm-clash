-- | The addresses and bits of the registers through which the processor drives the chip, for the hardware and for the software.
-- Addresses are in words of 32 bits; the bus of openllm-clash reaches 1,024 of them (4 KiB). The meaning of each register is in
-- doc/board.md.
module OpenVLM.Board.RegisterMap
  ( Register(..), wordAddress, byteAddress, identification, version
  , encoderBit, languageBit, busyBit, finishedBit, readErrorBit, writeErrorBit, encoderBusyBit, languageBusyBit
  , settingCount, candidateCount, candidateStride, validBit
  , TestRegister(..), testAddress, testIdentification, testVersion, fillCode, checkCode
  ) where

import Clash.Prelude
import OpenVLM.Board.RegisterBus (WordAddress)

data Register
  = Identification
  | Version
  | Control
  | Status
  | Image          -- ^ start of the chip's area of memory in the lower window, divided by 4,096
  | Cycles         -- ^ since the last start, while a stage works
  | Beats          -- ^ taken from memory since the last start
  | Progress       -- ^ the layer of each stage, and the group of patches of the encoder
  | Window         -- ^ the first beat that is in the lower window; the beats before it are in the upper one
  | Upper          -- ^ start of the upper window, divided by 4,096
  | EncoderStart   -- ^ the first of 16 registers: the setting of the encoder, field after field
  | LanguageStart  -- ^ the first of 16 registers: the setting of the language decoder, field after field
  | Candidates     -- ^ the first of two registers for each of the 20 best words: its row, then its value. Then the next position.
  deriving (Show, Eq, Enum, Bounded)

wordAddress :: Register -> WordAddress
wordAddress register' = case register' of
  Identification -> 0
  Version        -> 1
  Control        -> 2
  Status         -> 3
  Image          -> 4  -- the lower window
  Cycles         -> 5
  Beats          -> 6
  Progress       -> 7
  Window         -> 8
  Upper          -> 9
  EncoderStart   -> 16
  LanguageStart  -> 32
  Candidates     -> 64  -- 64 for each position, as in openllm-clash

byteAddress :: Register -> Int
byteAddress = (4 *) . fromIntegral . wordAddress

-- | "OVLM"
identification :: BitVector 32
identification = 0x4F564C4D

-- | To be raised whenever existing software would no longer work.
version :: BitVector 32
version = 2  -- 2: the two windows of memory

-- | Bits of 'Control' and 'Status'. A start sets one bit of 'Control': the encoder's, or the language decoder's. Writing a 1 to the
-- finished bit of 'Status' clears it.
encoderBit, languageBit, busyBit, finishedBit, readErrorBit, writeErrorBit, encoderBusyBit, languageBusyBit :: Int
encoderBit      = 0
languageBit     = 1
busyBit         = 0
finishedBit     = 1
readErrorBit    = 2
writeErrorBit   = 3
encoderBusyBit  = 4
languageBusyBit = 5

-- | Registers of each setting.
settingCount :: Int
settingCount = 16

-- | For each position, and the distance in bytes to those of the next one.
candidateCount, candidateStride :: Int
candidateCount = 20
candidateStride = 256

-- | Set in the row of a candidate if there is one.
validBit :: Int
validBit = 31

-- | The registers of the memory test ("OpenVLM.Board.MemoryTest"), a design of its own with the same connections. Where both
-- have a register, it has the same address and the same bits as above.
data TestRegister
  = TestIdentification
  | TestVersion
  | TestControl    -- ^ write bit 0 to start a job
  | TestStatus     -- ^ the bits of 'Status': busy, finished, read error, write error
  | TestImage      -- ^ as 'Image'
  | TestCycles     -- ^ of the last job
  | TestBeats      -- ^ read by the last job
  | TestWindow     -- ^ as 'Window'
  | TestUpper      -- ^ as 'Upper'
  | TestOperation  -- ^ 'fillCode' or 'checkCode'
  | TestFirst      -- ^ the first beat
  | TestCount      -- ^ beats in all
  | TestLength     -- ^ beats in each burst of a check, 1 to 64
  | TestStride     -- ^ beats from the start of one burst of a check to the next
  | TestSeed       -- ^ of the pattern
  | TestDelay      -- ^ cycles of the last job until its first beat came
  | TestWrong      -- ^ beats of the last check that were not the pattern
  | TestSum        -- ^ of all words of 32 bits that the last check read, modulo 2^32
  | TestWaiting    -- ^ the first of four: for each port, the cycles in which it had data to deliver and delivered none
  deriving (Show, Eq, Enum, Bounded)

testAddress :: TestRegister -> WordAddress
testAddress register' = case register' of
  TestIdentification -> 0
  TestVersion        -> 1
  TestControl        -> 2
  TestStatus         -> 3
  TestImage          -> 4
  TestCycles         -> 5
  TestBeats          -> 6
  TestWindow         -> 8
  TestUpper          -> 9
  TestOperation      -> 16
  TestFirst          -> 17
  TestCount          -> 18
  TestLength         -> 19
  TestStride         -> 20
  TestSeed           -> 21
  TestDelay          -> 22
  TestWrong          -> 23
  TestSum            -> 24
  TestWaiting        -> 28  -- to 31

-- | "OVMT"
testIdentification :: BitVector 32
testIdentification = 0x4F564D54

testVersion :: BitVector 32
testVersion = 1

-- | The operations: write the pattern, or read and compare with it.
fillCode, checkCode :: BitVector 32
fillCode  = 0
checkCode = 1
