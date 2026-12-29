-- Copied from openllm-clash, commit 425b9d6 (branch split-multipliers), haskell/src/OpenLLM/Board/MemoryPorts.hs, under the MIT licence:
-- Copyright (c) 2025-2026 Christophe Alexandre. Changed here: the module names, the types of the requests, which are
-- OpenVLM.Memory's, and the two windows of memory, with the cutting at pages and at the end of the upper window.
-- | Connects the single 512-bit memory port of the chip to four 128-bit AXI ports.
--
-- The chip's addresses count beats of 64 bytes in two windows of DRAM ('Windows'): the beats before 'border' (the weights) are in
-- the upper window, the others in the lower one, counted from 'border'. Writes always go to the lower window.
--
-- A burst is cut into pieces of at most 16 beats (1 KiB), which go to the ports in turn. A piece also ends where a page of 4 KiB
-- (64 beats) ends, by the rule of AXI, and where the upper window ends. Each port collects its data in a buffer of 64 beats, and
-- the buffers are emptied in the same turn, so the data keeps its order. A piece is only requested when the buffer has room for
-- it, so the ports never have to wait for the chip.
--
-- Writes are single beats and rare. They all go through port 0.
module OpenVLM.Board.MemoryPorts
  ( Page, Windows(..), PortErrors(..), memoryPorts
  ) where

import Clash.Prelude
import Data.Maybe (isJust, isNothing, fromMaybe)
import OpenVLM.Board.Axi
import OpenVLM.Engine (Beat)
import OpenVLM.Memory (Address, Burst(..), Memory(..), Requests(..), Write(..))

-- | A physical address divided by 4,096.
type Page = Unsigned 28

-- | Stay set once an error has been reported.
data PortErrors = PortErrors
  { readError  :: Bool
  , writeError :: Bool
  } deriving (Generic, NFDataX, Show, Eq)

-- | Where the chip's memory is: the lower window from page 'lower', and the beats before 'border' in the upper window from page
-- 'upper'. With 'border' 0, everything is in the lower window.
data Windows = Windows
  { lower  :: Page
  , upper  :: Page
  , border :: Address
  } deriving (Generic, NFDataX, Show, Eq)

-- | A physical address divided by 64: one beat.
type Place = Unsigned 34

-- | Part of a burst that is not requested yet: where it goes on, the beats left in this window, and the beats after them, from
-- the start of the lower window.
data Remaining = Remaining
  { onward :: Place
  , left  :: Unsigned 7
  , later :: Unsigned 7
  } deriving (Generic, NFDataX, Show, Eq)

data Request = Request (Unsigned 40) (Unsigned 5)  -- ^ byte address, beats of 64 bytes (1 to 16)
  deriving (Generic, NFDataX, Show, Eq)

memoryPorts
  :: forall dom. HiddenClockResetEnable dom
  => Signal dom Windows
  -> Requests dom
  -> Vec 4 (Signal dom MasterIn)
  -> (Memory dom, Vec 4 (Signal dom MasterOut), Signal dom PortErrors)
memoryPorts places Requests{burst = burst, taken = taken, writeRequest = writeRequest} ports =
  ( Memory { burstAccepted = isNothing <$> remaining, incoming = fmap snd <$> output
           , writeAccepted = writeFree, written = allWritten }
  , zipWith3 master indicesI requests ports
  , PortErrors <$> readFailure <*> writeFailure )
 where
  -- ---------------------------------------------------------------------------------------------------------
  -- Cutting bursts into pieces

  remaining :: Signal dom (Maybe Remaining)
  remaining = register Nothing (next <$> burst <*> places <*> pieceEnable <*> remaining)
  next b w enable now = case now of
    Nothing -> placed w <$> b
    Just r@(Remaining a n after)
      | not enable          -> now
      | size r < n          -> Just (Remaining (a + resize (size r)) (n - size r) after)
      | after == 0          -> Nothing
      | otherwise           -> Just (Remaining (start (lower w)) after 0)
  -- A burst in the upper window may go on in the lower one.
  placed w (Burst a n)
    | a < border w = let inside = if border w - a < resize n then truncateB (border w - a) else n
                     in Remaining (start (upper w) + resize a) inside (n - inside)
    | otherwise    = Remaining (start (lower w) + resize (a - border w)) n 0
  start page' = resize page' `shiftL` 6 :: Place
  -- At most 16 beats, and not beyond the end of the page.
  size (Remaining a n _) = minimum (16 :> n :> 64 - resize (truncateB a :: Unsigned 6) :> Nil) :: Unsigned 7
  piece r = Request (unpack (pack (onward r) ++# (0 :: BitVector 6))) (truncateB (size r))

  turn :: Signal dom (Unsigned 2)
  turn = register 0 ((\enable t -> if enable then t + 1 else t) <$> pieceEnable <*> turn)
  pieceEnable = (\r t free -> isJust r && free !! t) <$> remaining <*> turn <*> bundle (map roomFor readers)
  issued = (\k -> (\enable t r -> if enable && t == k then piece <$> r else Nothing) <$> pieceEnable <*> turn <*> remaining) <$> (0 :> 1 :> 2 :> 3 :> Nil)

  -- ---------------------------------------------------------------------------------------------------------
  -- One reader per port, and putting the pieces back in order

  readers = zipWith3 portReader ports issued removals
  requests = map requested readers

  outTurn :: Signal dom (Unsigned 2)
  outTurn = register 0 ((\free t f -> case f of { Just (True, _) | free -> t + 1; _ -> t }) <$> outFree <*> outTurn <*> chosen)
  chosen = (!!) <$> bundle (map front readers) <*> outTurn
  removals = (\k -> (\free t -> free && t == k) <$> outFree <*> outTurn) <$> (0 :> 1 :> 2 :> 3 :> Nil)
  -- A beat that the model does not take at once waits in "spare". So the ports do not depend on "taken" in the same
  -- cycle, which would be a long path to all four buffers.
  outFree = isNothing <$> spare
  arrival = mux outFree chosen (pure Nothing)
  outputFree = (\t o -> t || isNothing o) <$> taken <*> output
  output = register Nothing (mux outputFree (mux outFree arrival spare) output) :: Signal dom (Maybe (Bool, Beat))
  spare = register Nothing (mux outputFree (pure Nothing) (mux outFree arrival spare)) :: Signal dom (Maybe (Bool, Beat))

  readFailure = register False ((||) <$> readFailure <*> (or <$> bundle (map ((\m -> rvalid m && rresp m /= 0) <$>) ports)))

  -- ---------------------------------------------------------------------------------------------------------
  -- Writes: an address, four parts of the data, and an answer once the data is visible

  port0 = head ports
  writeAddress = register Nothing ((\w ws free ready a -> case w of
      Just (Write p _ _) | free -> Just (unpack (pack (start (lower ws) + resize (p - border ws)) ++# (0 :: BitVector 6)))
      _ | ready     -> Nothing
        | otherwise -> a) <$> writeRequest <*> places <*> writeFree <*> (awready <$> port0) <*> writeAddress) :: Signal dom (Maybe (Unsigned 40))
  partsLeft = register 0 ((\w free ready n -> if isJust w && free then 4 else if ready && n /= 0 then n - 1 else n)
                          <$> writeRequest <*> writeFree <*> (wready <$> port0) <*> partsLeft) :: Signal dom (Unsigned 3)
  parts = delay (0, 0) ((\w free ready (m, d) -> case w of
      Just (Write _ mask v) | free -> (mask, v)
      _ | ready     -> (m `shiftR` 16, d `shiftR` 128)
        | otherwise -> (m, d)) <$> writeRequest <*> writeFree <*> (wready <$> port0) <*> parts) :: Signal dom (BitVector 64, Beat)
  writeFree = (\a n o -> isNothing a && n == 0 && o /= maxBound) <$> writeAddress <*> partsLeft <*> unanswered
  unanswered = register 0 ((\w free m n -> (if isJust w && free then 1 else 0) + n - (if bvalid m then 1 else 0))
                           <$> writeRequest <*> writeFree <*> port0 <*> unanswered) :: Signal dom (Unsigned 3)
  allWritten = (== 0) <$> unanswered
  writeFailure = register False ((\m e -> e || (bvalid m && bresp m /= 0)) <$> port0 <*> writeFailure)

  -- ---------------------------------------------------------------------------------------------------------

  master :: Index 4 -> Signal dom (Maybe Request) -> Signal dom MasterIn -> Signal dom MasterOut
  master k request _ = (\r a n (m, d) -> MasterOut
    { araddr = maybe 0 (\(Request picker _) -> picker) r
    , arlen = maybe 0 (\(Request _ beats') -> resize beats' * 4 - 1) r
    , arvalid = isJust r
    , arsize = 4, arburst = 1, arcache = 3, arprot = 0, rready = True
    , awaddr = fromMaybe 0 a, awlen = 3, awvalid = isJust a
    , awsize = 4, awburst = 1, awcache = 3, awprot = 0
    , wdata = truncateB d, wstrb = truncateB m, wlast = n == 1, wvalid = n /= 0
    , bready = True
    }) <$> request <*> only Nothing writeAddress <*> only 0 partsLeft <*> only (0, 0) parts
   where
    only :: a -> Signal dom a -> Signal dom a
    only none s = if k == 0 then s else pure none

data ReadPort dom = ReadPort
  { roomFor   :: Signal dom Bool                  -- ^ for a whole piece, and the last request is on its way
  , requested :: Signal dom (Maybe Request)
  , front     :: Signal dom (Maybe (Bool, Beat))  -- ^ oldest beat, and whether it ends a piece
  }

portReader
  :: forall dom. HiddenClockResetEnable dom
  => Signal dom MasterIn
  -> Signal dom (Maybe Request)   -- ^ at most every fourth cycle, and only with room
  -> Signal dom Bool              -- ^ remove the front
  -> ReadPort dom
portReader port issue removal = ReadPort room request oldest
 where
  request = register Nothing ((\i ready r -> if isJust i then i else if ready then Nothing else r) <$> issue <*> (arready <$> port) <*> request)

  -- Beats requested or in the buffer.
  reserved = register 0 ((\i gone n -> n + maybe 0 (\(Request _ k) -> resize k) i - (if gone then 1 else 0)) <$> issue <*> removed <*> reserved) :: Signal dom (Unsigned 7)
  -- Late by a cycle, which is why requests need a distance.
  room = register False ((\n r i -> n <= 48 && isNothing r && isNothing i) <$> reserved <*> request <*> issue)

  -- Four parts make a beat.
  part = register 0 ((\m n -> if rvalid m then n + 1 else n) <$> port <*> part) :: Signal dom (Unsigned 2)
  beat' = delay 0 ((\m old -> if rvalid m then rdata m ++# slice d511 d128 old else old) <$> port <*> beat') :: Signal dom Beat
  complete = register Nothing ((\m n -> if rvalid m && n == 3 then Just (rlast m) else Nothing) <$> port <*> part)

  writePointer, readPointer :: Signal dom (Unsigned 6)
  writePointer = register 0 ((\c n -> if isJust c then n + 1 else n) <$> complete <*> writePointer)
  readPointer = register 0 ((\l n -> if l then n + 1 else n) <$> refill <*> readPointer)
  buffer = asyncRam d64 readPointer ((\c a v -> (\l -> (a, (l, v))) <$> c) <$> complete <*> writePointer <*> beat')

  -- The oldest beat waits in a register.
  oldest = register Nothing ((\l p v old -> if l then Just v else if p then Nothing else old) <$> refill <*> removal <*> buffer <*> oldest)
  refill = (\p w r old -> w /= r && (p || isNothing old)) <$> removal <*> writePointer <*> readPointer <*> oldest
  removed = (\p old -> p && isJust old) <$> removal <*> oldest
