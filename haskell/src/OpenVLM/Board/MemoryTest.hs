-- | A design of its own that checks the board's memory and measures its speed (make bitstream-memory-test, ./openvlm memory-test).
-- It reads and writes through the chip's memory ports ("OpenVLM.Board.MemoryPorts"), with the same two windows, and has the same
-- connections to the outside as "OpenVLM.Board", so it is built and loaded in the same way.
--
-- The idea and the pattern come from openllm-clash's memory test (commit e1b01d4, haskell/src/OpenLLM/Board/MemoryTest.hs, under
-- the MIT licence: Copyright (c) 2025-2026 Christophe Alexandre). The jobs are ours: bursts of any length and distance, because
-- short reads are what may make our steps slower than simulated, and the windows of our memory ports.
--
-- A job fills beats with a pattern that depends on the seed and on the beat's address, or reads them back, compares them with the
-- pattern and adds up all their words. The sum lets the software check memory that it wrote itself.
module OpenVLM.Board.MemoryTest
  ( Operation(..), Job(..), Results(..), patternAt, tester, memoryTest, memoryTestTop
  ) where

import Clash.Prelude
import Data.Maybe (fromMaybe, isJust)
import OpenVLM.Arithmetic (flagDelay)
import OpenVLM.Board.Axi
import OpenVLM.Board.MemoryPorts (PortErrors(..), Windows(..), memoryPorts)
import OpenVLM.Board.RegisterBus (WordAddress, registerBus)
import OpenVLM.Board.RegisterMap
import OpenVLM.Engine (Beat)
import OpenVLM.Memory (Address, Burst(..), Memory(..), Requests(..), Write(..))

data Operation = Fill | Check
  deriving (Generic, NFDataX, Show, Eq)

-- | Fill 'amount' beats from 'origin' on, or read them in bursts of 'size' beats that start 'stride' beats apart.
data Job = Job
  { operation :: Operation
  , origin    :: Address
  , amount    :: Unsigned 26
  , size      :: Unsigned 7      -- ^ 1 to 64; any other counts as 64
  , stride    :: Address
  , seed      :: BitVector 32
  } deriving (Generic, NFDataX, Show, Eq)

-- | Of the last job.
data Results = Results
  { spent    :: Unsigned 32   -- ^ cycles
  , waited   :: Unsigned 32   -- ^ cycles until the first beat came
  , received :: Unsigned 32   -- ^ beats
  , wrong    :: Unsigned 32   -- ^ beats that were not the pattern
  , checksum :: BitVector 32  -- ^ of all words read, modulo 2^32
  } deriving (Generic, NFDataX, Show, Eq)

-- | What a beat holds after a fill: 16 words, each from the seed, the beat's address and its place in the beat. Word 0 is in the
-- lowest bits, as it is in memory.
patternAt :: BitVector 32 -> Address -> Beat
patternAt s a = pack (map word (reverse indicesI))
 where
  word :: Index 16 -> BitVector 32
  word i = rotateL s (fromIntegral i) `xor` (pack a ++# pack (fromIntegral i :: Unsigned 6))

sizeOf :: Job -> Unsigned 7
sizeOf j = if size j == 0 || size j > 64 then 64 else size j

-- | Runs the jobs on the memory. Every incoming beat is taken at once.
tester
  :: forall dom. HiddenClockResetEnable dom
  => Signal dom (Maybe Job)  -- ^ for one cycle: start this job; never while one is under way
  -> Memory dom
  -> (Requests dom, Signal dom Bool, Signal dom Results)   -- ^ requests; the job has ended, for one cycle; results
tester begin memory = (Requests bursts arrived writes, ended, results)
 where
  starting = isJust <$> begin
  job = register (Job Fill 0 0 64 64 0) (fromMaybe <$> job <*> begin)

  -- Reading: where the next burst starts, and the beats still to ask for.
  asking = register (0, 0) (nextAsk <$> begin <*> job <*> burstAccepted memory <*> asking)
  nextAsk :: Maybe Job -> Job -> Bool -> (Address, Unsigned 26) -> (Address, Unsigned 26)
  nextAsk (Just j) _ _ _ = (origin j, if operation j == Check then amount j else 0)
  nextAsk Nothing j accepted (here, left)
    | accepted && left /= 0 = (here + stride j, left - min (resize (sizeOf j)) left)
    | otherwise             = (here, left)
  bursts = (\j (here, left) -> if left == 0 then Nothing else Just (Burst here (resize (min (resize (sizeOf j)) left)))) <$> job <*> asking

  -- Where the beat that arrives now belongs: the start of its burst, and its place in the burst.
  arrived = isJust <$> incoming memory
  receiving = register (0, 0) (nextPlace <$> begin <*> job <*> arrived <*> receiving)
  nextPlace :: Maybe Job -> Job -> Bool -> (Address, Unsigned 7) -> (Address, Unsigned 7)
  nextPlace (Just j) _ _ _ = (origin j, 0)
  nextPlace Nothing j a (base, i)
    | a && i + 1 == sizeOf j = (base + stride j, 0)
    | a                      = (base, i + 1)
    | otherwise              = (base, i)
  placeNow = (\(base, i) -> base + resize i) <$> receiving

  -- Filling: one beat after the other, through the queue of writes.
  filling = register (0, 0) (nextFill <$> begin <*> writeAccepted memory <*> filling)
  nextFill :: Maybe Job -> Bool -> (Address, Unsigned 26) -> (Address, Unsigned 26)
  nextFill (Just j) _ _ = (origin j, if operation j == Fill then amount j else 0)
  nextFill Nothing accepted (here, left)
    | accepted && left /= 0 = (here + 1, left - 1)
    | otherwise             = (here, left)
  writes = (\j (here, left) -> if left == 0 then Nothing else Just (Write here maxBound (patternAt (seed j) here))) <$> job <*> filling

  -- A fill is over once its last write is visible; a write accepted in the last cycle may not be counted as open yet.
  underway = register False ((\s o u -> s || (u && not o)) <$> starting <*> over <*> underway)
  over = (\u s j (_, left) leftBefore w n a -> u && not s && case operation j of
            Fill  -> left == 0 && leftBefore == 0 && w
            Check -> amount j == 0 || (a && n + 1 == resize (amount j)))
         <$> underway <*> starting <*> job <*> filling <*> register 0 (snd <$> filling) <*> written memory <*> received <*> arrived
  -- The comparison and the sum take a few cycles more than the last beat.
  ended = flagDelay d10 ((&&) <$> underway <*> over)

  counter :: Signal dom Bool -> Signal dom (Unsigned 32)
  counter event = n where n = register 0 ((\s e v -> if s then 0 else if e then v + 1 else v) <$> starting <*> event <*> n)
  received = counter arrived

  beatNow = register 0 (fromMaybe 0 <$> incoming memory)
  fresh = register False arrived
  placeThen = register 0 placeNow
  differs = register False ((\f j b p -> f && b /= patternAt (seed j) p) <$> fresh <*> job <*> beatNow <*> placeThen)

  -- The 16 words of a beat in a tree of adders, one level per cycle.
  sumOfWords = head <$> halved @1 (halved @2 (halved @4 (halved @8 (unpack <$> beatNow))))
  halved :: forall n. KnownNat n => Signal dom (Vec (n * 2) (BitVector 32)) -> Signal dom (Vec n (BitVector 32))
  halved = register (repeat 0) . fmap (map (fold (+)) . unconcat d2)
  checksum' = register 0 ((\s e v old -> if s then 0 else if e then old + v else old) <$> starting <*> flagDelay d4 fresh <*> sumOfWords <*> checksum')

  results = Results <$> counter underway <*> counter ((&&) <$> underway <*> ((== 0) <$> received)) <*> received <*> counter differs <*> checksum'

memoryTest
  :: forall dom. HiddenClockResetEnable dom
  => Signal dom LiteIn
  -> Vec 4 (Signal dom MasterIn)
  -> (Signal dom LiteOut, Vec 4 (Signal dom MasterOut), Signal dom Bool)
memoryTest bus ports = (answer, masters, finished)
 where
  (answer, written', readAt) = registerBus bus content
  word :: TestRegister -> BitVector 32 -> Signal dom (BitVector 32)
  word name initial = r
   where r = register initial ((\w old -> case w of { Just (a, v) | a == testAddress name -> v; _ -> old }) <$> written' <*> r)
  field :: KnownNat n => TestRegister -> BitVector 32 -> Signal dom (Unsigned n)
  field name initial = resize . (unpack :: BitVector 32 -> Unsigned 32) <$> word name initial
  windows = Windows <$> field TestImage 0 <*> field TestUpper 0 <*> field TestWindow 0
  operation' = (\v -> if v == checkCode then Check else Fill) <$> word TestOperation fillCode
  jobs = Job <$> operation' <*> field TestFirst 0 <*> field TestCount 0 <*> field TestLength 64 <*> field TestStride 64 <*> word TestSeed 0

  command name b = (\case { Just (a, v) -> a == testAddress name && testBit v b; _ -> False }) <$> written'
  begin = register Nothing ((\c b j -> if c && not b then Just j else Nothing) <$> command TestControl 0 <*> busy <*> jobs)
  starting = isJust <$> begin
  active = register False ((\s e a -> s || (a && not e)) <$> starting <*> ended <*> active)
  busy = (||) <$> active <*> starting
  finished = register False ((\c e s old -> e || (old && not c && not s)) <$> command TestStatus finishedBit <*> ended <*> starting <*> finished)

  (memory, masters, errors) = memoryPorts windows requests ports
  (requests, ended, results) = tester begin memory

  -- For each port, the cycles in which it had data to deliver and delivered none.
  waiting = zipWith waitingOf ports masters
  waitingOf port master = counter (register False ((\n m -> n /= 0 && not (rvalid m)) <$> open <*> port))
   where
    open = register 0 ((\i o n -> n + (if arvalid o && arready i then resize (arlen o) + 1 else 0) - (if rvalid i then 1 else 0))
                       <$> port <*> master <*> open) :: Signal dom (Unsigned 10)
  counter :: Signal dom Bool -> Signal dom (Unsigned 32)
  counter event = n where n = register 0 ((\s e v -> if s then 0 else if e then v + 1 else v) <$> starting <*> event <*> n)

  content = register 0 (fold (.|.) <$> bundle (map look shown))
  look :: (WordAddress, Signal dom (BitVector 32)) -> Signal dom (BitVector 32)
  look (a, v) = (\r v' -> if r == a then v' else 0) <$> readAt <*> v
  shown =
       (testAddress TestIdentification, pure testIdentification)
    :> (testAddress TestVersion, pure testVersion)
    :> (testAddress TestStatus, (\(PortErrors r w) f a -> 0 ++# pack w ++# pack r ++# pack f ++# pack a) <$> errors <*> finished <*> active)
    :> (testAddress TestImage, word TestImage 0)
    :> (testAddress TestUpper, word TestUpper 0)
    :> (testAddress TestWindow, word TestWindow 0)
    :> (testAddress TestOperation, word TestOperation fillCode)
    :> (testAddress TestFirst, word TestFirst 0)
    :> (testAddress TestCount, word TestCount 0)
    :> (testAddress TestLength, word TestLength 64)
    :> (testAddress TestStride, word TestStride 64)
    :> (testAddress TestSeed, word TestSeed 0)
    :> (testAddress TestCycles, pack . spent <$> results)
    :> (testAddress TestDelay, pack . waited <$> results)
    :> (testAddress TestBeats, pack . received <$> results)
    :> (testAddress TestWrong, pack . wrong <$> results)
    :> (testAddress TestSum, checksum <$> results)
    :> (testAddress TestWaiting, pack <$> waiting !! (0 :: Index 4))
    :> (testAddress TestWaiting + 1, pack <$> waiting !! (1 :: Index 4))
    :> (testAddress TestWaiting + 2, pack <$> waiting !! (2 :: Index 4))
    :> (testAddress TestWaiting + 3, pack <$> waiting !! (3 :: Index 4))
    :> Nil

-- | With the port names that the block design of tools/board.tcl connects to the processor, as "OpenVLM.Board".
{-# ANN memoryTestTop
  (Synthesize
    { t_name   = "memory_test"
    , t_inputs =
        [ PortName "clk", PortName "rst"
        , PortProduct "s_axi" [ PortName "awaddr", PortName "awvalid", PortName "wdata", PortName "wstrb", PortName "wvalid", PortName "bready"
                              , PortName "araddr", PortName "arvalid", PortName "rready" ]
        , PortProduct "m0_axi" [ PortName "arready", PortName "rdata", PortName "rresp", PortName "rlast", PortName "rvalid", PortName "awready", PortName "wready", PortName "bresp", PortName "bvalid" ]
        , PortProduct "m1_axi" [ PortName "arready", PortName "rdata", PortName "rresp", PortName "rlast", PortName "rvalid", PortName "awready", PortName "wready", PortName "bresp", PortName "bvalid" ]
        , PortProduct "m2_axi" [ PortName "arready", PortName "rdata", PortName "rresp", PortName "rlast", PortName "rvalid", PortName "awready", PortName "wready", PortName "bresp", PortName "bvalid" ]
        , PortProduct "m3_axi" [ PortName "arready", PortName "rdata", PortName "rresp", PortName "rlast", PortName "rvalid", PortName "awready", PortName "wready", PortName "bresp", PortName "bvalid" ]
        ]
    , t_output = PortProduct ""
        [ PortProduct "s_axi" [ PortName "awready", PortName "wready", PortName "bresp", PortName "bvalid", PortName "arready", PortName "rdata", PortName "rresp", PortName "rvalid" ]
        , PortProduct "m0_axi" [ PortName "araddr", PortName "arlen", PortName "arsize", PortName "arburst", PortName "arcache", PortName "arprot", PortName "arvalid", PortName "rready"
                               , PortName "awaddr", PortName "awlen", PortName "awsize", PortName "awburst", PortName "awcache", PortName "awprot", PortName "awvalid"
                               , PortName "wdata", PortName "wstrb", PortName "wlast", PortName "wvalid", PortName "bready" ]
        , PortProduct "m1_axi" [ PortName "araddr", PortName "arlen", PortName "arsize", PortName "arburst", PortName "arcache", PortName "arprot", PortName "arvalid", PortName "rready"
                               , PortName "awaddr", PortName "awlen", PortName "awsize", PortName "awburst", PortName "awcache", PortName "awprot", PortName "awvalid"
                               , PortName "wdata", PortName "wstrb", PortName "wlast", PortName "wvalid", PortName "bready" ]
        , PortProduct "m2_axi" [ PortName "araddr", PortName "arlen", PortName "arsize", PortName "arburst", PortName "arcache", PortName "arprot", PortName "arvalid", PortName "rready"
                               , PortName "awaddr", PortName "awlen", PortName "awsize", PortName "awburst", PortName "awcache", PortName "awprot", PortName "awvalid"
                               , PortName "wdata", PortName "wstrb", PortName "wlast", PortName "wvalid", PortName "bready" ]
        , PortProduct "m3_axi" [ PortName "araddr", PortName "arlen", PortName "arsize", PortName "arburst", PortName "arcache", PortName "arprot", PortName "arvalid", PortName "rready"
                               , PortName "awaddr", PortName "awlen", PortName "awsize", PortName "awburst", PortName "awcache", PortName "awprot", PortName "awvalid"
                               , PortName "wdata", PortName "wstrb", PortName "wlast", PortName "wvalid", PortName "bready" ]
        , PortName "finished" ]
    }) #-}
{-# OPAQUE memoryTestTop #-}
memoryTestTop
  :: Clock System -> Reset System
  -> Signal System LiteIn
  -> Signal System MasterIn -> Signal System MasterIn -> Signal System MasterIn -> Signal System MasterIn
  -> ( Signal System LiteOut
     , Signal System MasterOut, Signal System MasterOut, Signal System MasterOut, Signal System MasterOut
     , Signal System Bool )
memoryTestTop clk rst bus a b c d = withClockResetEnable clk rst enableGen $
  let (answer, masters, interrupt) = memoryTest bus (a :> b :> c :> d :> Nil)
      port = (masters !!) :: Index 4 -> Signal System MasterOut
  in (answer, port 0, port 1, port 2, port 3, interrupt)
