-- | What the sequencers of the encoder and of the language decoder share on their way to DRAM: the reader, which asks for a list of
-- pieces in bursts and counts the beats as they come back, and the queue of writes.
module OpenVLM.Memory
  ( Address, Burst(..), Write(..), Memory(..), Requests(..), Piece, Reception(..), reader, writeQueue
  ) where

import Clash.Prelude
import Data.Maybe (isJust)
import OpenVLM.Engine (Beat)

-- | In beats of 64 bytes.
type Address = Unsigned 26

-- | Up to 64 beats.
data Burst = Burst
  { from  :: Address
  , count :: Unsigned 7
  } deriving (Generic, NFDataX, Show, Eq)

data Write = Write
  { place :: Address
  , bytes :: BitVector 64   -- ^ which bytes to write, lowest bit first
  , beat  :: Beat
  } deriving (Generic, NFDataX, Show, Eq)

-- | What the memory tells a sequencer.
data Memory dom = Memory
  { burstAccepted :: Signal dom Bool
  , incoming      :: Signal dom (Maybe Beat)  -- ^ stays until it is taken
  , writeAccepted :: Signal dom Bool
  , written       :: Signal dom Bool          -- ^ all accepted writes are visible to reads
  }

data Requests dom = Requests
  { burst        :: Signal dom (Maybe Burst)  -- ^ stays until it is accepted
  , taken        :: Signal dom Bool           -- ^ the incoming beat is used in this cycle
  , writeRequest :: Signal dom (Maybe Write)  -- ^ stays until it is accepted
  }

-- | Piece k of a step: where it starts and how many beats it has. Nothing after the last one.
type Piece = Maybe (Address, Unsigned 18)

-- | Where the beats are, as they come back.
data Reception = Reception
  { pieceAt     :: Unsigned 7
  , beatAt      :: Unsigned 18
  , pieceLength :: Unsigned 18   -- ^ of the present piece; 0 once all pieces are in
  } deriving (Generic, NFDataX, Show, Eq)

-- | Reads the pieces of a step, one after the other, in bursts of at most 64 beats. The pieces of a step are known from its second
-- cycle on; counters start again in its first.
reader
  :: forall dom. HiddenClockResetEnable dom
  => Signal dom Bool                              -- ^ the first cycle of a step
  -> Signal dom Bool                              -- ^ the second cycle of a step
  -> (Signal dom (Unsigned 7) -> Signal dom Piece) -- ^ the pieces of the present step
  -> Signal dom Bool                              -- ^ the memory accepted the burst
  -> Signal dom Bool                              -- ^ the incoming beat is taken
  -> (Signal dom (Maybe Burst), Signal dom Reception, Signal dom Reception)   -- ^ bursts; where the beats are now, and in the next cycle
reader beginning beginningLate pieceNow accepted taken' = (bursts, reception, receptionNext)
 where
  asking :: Signal dom (Unsigned 7, Address, Unsigned 18)
  asking = register (0, 0, 0) (nextRead <$> beginning <*> beginningLate <*> asking <*> accepted <*> upcoming <*> pieceNow (pure 0))
  -- The piece after the present one, found a cycle ahead in a register: the pieces after k + 1 and after k + 2 side by side.
  upcoming = register Nothing ((\b l (_, _, left) a one two -> if not b && not l && left /= 0 && a && left <= 64 then two else one)
                               <$> beginning <*> beginningLate <*> asking <*> accepted
                               <*> pieceNow ((\(k, _, _) -> k + 1) <$> asking) <*> pieceNow ((\(k, _, _) -> k + 2) <$> asking))
  nextRead b l (k, address, left) a following firstPiece
    | b = (0, 0, 0)
    | l = maybe (0, 0, 0) (\(x, n) -> (0, x, n)) firstPiece   -- the registers of the addresses are ready a cycle after the step begins
    | left == 0 = (k, address, left)   -- everything asked for: the piece counter must not wrap around and read again
    | a && left <= 64 = maybe (k + 1, 0, 0) (\(x, n) -> (k + 1, x, n)) following
    | a = (k, address + 64, left - 64)
    | otherwise = (k, address, left)
  bursts = (\b (_, address, left) -> if b || left == 0 then Nothing else Just (Burst address (resize (min 64 left))))
           <$> beginning <*> asking

  -- Piece, beat, and the length of the piece, kept so that the end of a piece is one comparison.
  reception = register (Reception 0 0 0) receptionNext
  receptionNext = (\b t r@(Reception k i n) first following -> if b then Reception 0 0 (lengthOf first) else if not t then r else
                      if i + 1 == n then Reception (k + 1) 0 (lengthOf following) else Reception k (i + 1) n)
                  <$> beginning <*> taken' <*> reception <*> pieceNow (pure 0) <*> pieceNow ((\r -> pieceAt r + 1) <$> reception)
  lengthOf = maybe 0 snd

-- | Writes wait in a queue of 64. Two can arise in one cycle: both go in at once, into two memories that take turns, the even
-- places in one and the odd in the other. Both inputs come from registers, so that their addresses are calculated in the cycle
-- before. The queue must have room for two more in every cycle.
writeQueue
  :: forall dom. HiddenClockResetEnable dom
  => Signal dom (Maybe Write)    -- ^ first
  -> Signal dom (Maybe Write)    -- ^ second
  -> Signal dom Bool             -- ^ the memory accepted the write
  -> (Signal dom (Maybe Write), Signal dom (Unsigned 6), Signal dom Bool)
     -- ^ to the memory; how many wait in the queue; nothing waits anywhere
writeQueue firstWrite secondWrite accepted = (writes, queued, idle)
 where
  -- The write for place writeIn, and the one for the place after it.
  pair = (\f s -> case f of
      Nothing -> (s, Nothing)
      Just _ -> (f, s)) <$> firstWrite <*> secondWrite
  writeIn = register (0 :: Unsigned 6) ((\(a, b) n -> n + one a + one b) <$> pair <*> writeIn)
  one = maybe 0 (const 1)
  writeOut = register (0 :: Unsigned 6) ((\o a n -> if isJust o && a then n + 1 else n) <$> writes <*> accepted <*> writeOut)
  half n = truncateB (n `shiftR` 1) :: Unsigned 5
  bankWrite side = (\(a, b) n -> if lsb n == side then (,) (half n) <$> a else (,) (half (n + 1)) <$> b) <$> pair <*> writeIn
  evens = asyncRam d32 (half <$> writeOut) (bankWrite 0)
  odds = asyncRam d32 (half <$> writeOut) (bankWrite 1)
  writes = (\i o e d -> if i == o then Nothing else Just (if lsb o == 0 then e else d)) <$> writeIn <*> writeOut <*> evens <*> odds
  queued = (-) <$> writeIn <*> writeOut
  idle = (\q f s -> q == 0 && not (isJust f) && not (isJust s)) <$> queued <*> firstWrite <*> secondWrite
