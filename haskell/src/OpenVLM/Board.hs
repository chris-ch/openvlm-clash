-- | The complete design for the FPGA of the KR260: both halves on one set of blocks ("OpenVLM.Chip"), with the memory ports
-- and the register bus of openllm-clash, used as a library, and the registers of "OpenVLM.Board.Registers". Everything outside
-- is standard AXI, so it connects directly to the processor: four 128-bit ports to DRAM, one AXI-Lite port for the registers,
-- and an interrupt.
--
-- > processor --AXI-Lite--> registers --settings, starts--> chip --bursts, writes--> memory ports --4 x AXI--> DRAM
module OpenVLM.Board
  ( board, boardTop, pageCutter
  ) where

import Clash.Prelude
import OpenLLM.Board.Axi (LiteIn, LiteOut, MasterIn, MasterOut)
import OpenLLM.Board.MemoryPorts (memoryPorts)
import qualified OpenLLM.Transformer.Reader as Library
import qualified OpenLLM.Transformer.Transformer as Library
import OpenVLM.Board.Registers (registers)
import OpenVLM.Chip (chip)
import OpenVLM.Memory (Burst(..), Memory(..), Requests(..), Write(..))

board
  :: HiddenClockResetEnable dom
  => Signal dom LiteIn
  -> Vec 4 (Signal dom MasterIn)
  -> (Signal dom LiteOut, Vec 4 (Signal dom MasterOut), Signal dom Bool)
board bus ports = (answer, masters, interrupt)
 where
  (vision, speech, requests, best) = chip encoderStart languageStart (ours memory { Library.burstAccepted = accepted })
  (pieces, accepted) = pageCutter (burst requests) (Library.burstAccepted memory)
  (memory, masters, errors) = memoryPorts image (theirs requests { burst = pieces }) ports
  (answer, encoderStart, languageStart, image, interrupt) = registers bus vision speech (taken requests) errors best

-- | Bursts cut where a page of 4 KiB (64 beats) ends, because the memory ports of openllm-clash keep a burst within one page; the
-- sequencers' bursts of up to 64 beats start anywhere, so they become one or two pieces. The beats come back in the same order, so
-- the sequencers do not notice. A burst is accepted in the cycle its last piece is.
pageCutter
  :: HiddenClockResetEnable dom
  => Signal dom (Maybe Burst)  -- ^ from the sequencers, held until accepted
  -> Signal dom Bool           -- ^ the memory ports accept the piece offered
  -> (Signal dom (Maybe Burst), Signal dom Bool)
pageCutter burst' portsAccept = (offered, acceptedWhole)
 where
  rest = register Nothing (next <$> now <*> portsAccept <*> rest)
  now = (\r b -> maybe b Just r) <$> rest <*> burst'
  offered = fmap piece <$> now
  piece (Burst a n) = Burst a (min n (64 - resize (a `mod` 64)))
  next b ok r = case b of
    Just whole@(Burst a n) | ok -> let Burst _ m = piece whole in if m < n then Just (Burst (a + resize m) (n - m)) else Nothing
    _ -> r
  -- The sequencers' burst is done once nothing of it is left for later.
  acceptedWhole = (\ok -> (ok &&) . maybe False (\(Burst a n) -> n <= 64 - resize (a `mod` 64))) <$> portsAccept <*> now

-- | The requests of the chip, in the types of openllm-clash: the same fields.
theirs :: Requests dom -> Library.Requests dom
theirs (Requests b t w) = Library.Requests (fmap (\(Burst a n) -> Library.Burst a n) <$> b) t (fmap (\(Write p m v) -> Library.Write p m v) <$> w)

-- | What the memory ports tell the chip.
ours :: Library.Memory dom -> Memory dom
ours (Library.Memory a i w v) = Memory a i w v

-- | With the ports of openllm-clash's accelerator, so that its block design (tools/board.tcl there) connects it to the processor.
{-# ANN boardTop
  (Synthesize
    { t_name   = "board"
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
{-# OPAQUE boardTop #-}
boardTop
  :: Clock System -> Reset System
  -> Signal System LiteIn
  -> Signal System MasterIn -> Signal System MasterIn -> Signal System MasterIn -> Signal System MasterIn
  -> ( Signal System LiteOut
     , Signal System MasterOut, Signal System MasterOut, Signal System MasterOut, Signal System MasterOut
     , Signal System Bool )
boardTop clk rst bus a b c d = withClockResetEnable clk rst enableGen $
  let (answer, masters, interrupt) = board bus (a :> b :> c :> d :> Nil)
      port = (masters !!) :: Index 4 -> Signal System MasterOut
  in (answer, port 0, port 1, port 2, port 3, interrupt)
