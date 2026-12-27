-- | Both stages on one set of calculating blocks: the encoder sequencer and the language sequencer take turns on the matrix
-- engine, the attention unit, the conversion to INT8 and the vector unit, and on the memory. The language decoder has them while it
-- works; otherwise the encoder. The software starts one stage at a time: a start that comes while the other stage works is ignored.
--
-- > encoder sequencer  --\                  /-> engine, attention, converter, vector unit
-- >                       >- multiplexers -<
-- > language sequencer --/                  \-> DRAM
--
-- The encoder writes its image vectors straight into x of the language decoder, at the positions of the picture: the software puts
-- that place in its setting.
module OpenVLM.Chip
  ( chip, chipTop, chipSimulationTop
  ) where

import Clash.Prelude
import Clash.Annotations.SynthesisAttributes (Attr(StringAttr), annotate)
import qualified OpenVLM.Blocks as Blocks
import qualified OpenVLM.Vision.Layers as Vision
import OpenVLM.Engine (Beat)
import qualified OpenVLM.Language.Layers as Language
import OpenVLM.Memory (Burst, Memory(..), Requests(..), Write)

chip
  :: forall dom. HiddenClockResetEnable dom
  => Signal dom (Maybe Vision.Start)
  -> Signal dom (Maybe Language.Start)
  -> Memory dom
  -> (Signal dom Vision.Progress, Signal dom Language.Progress, Requests dom, Signal dom Language.Best)
chip encoderStart languageStart memory = (vision, language, requests, best)
 where
  -- Which sequencer has the blocks and the memory: registers of the sequencers, which say whether they work. It changes only
  -- between two steps.
  (vision, encoderTurn, Requests eb et ew, encoderInputs) =
    Vision.sequencer (mux languageTurn (pure Nothing) encoderStart) (share (not <$> languageTurn)) outputs
  (language, languageTurn, Requests lb lt lw, best, languageInputs) =
    Language.sequencer (mux encoderTurn (pure Nothing) languageStart) (share languageTurn) outputs
  outputs = Blocks.blocks (mux languageTurn languageInputs encoderInputs)
  requests = Requests (mux languageTurn lb eb) (mux languageTurn lt et) (mux languageTurn lw ew)
  -- The memory as one sequencer sees it: nothing arrives for the other one.
  share turn = Memory ((&&) <$> turn <*> burstAccepted memory) (mux turn (incoming memory) (pure Nothing))
                      ((&&) <$> turn <*> writeAccepted memory) (written memory)

-- | Both stages, to measure their size and speed with Vivado: a register on every port. A beat that arrives goes to blocks all
-- over the device: Vivado may copy its register near each of them.
{-# ANN chipTop
  (Synthesize
    { t_name   = "chip"
    , t_inputs = [ PortName "clk", PortName "rst", PortName "en", PortName "encoder_start", PortName "language_start"
                 , PortName "burst_accepted", PortName "incoming", PortName "write_accepted", PortName "written" ]
    , t_output = PortProduct "" [ PortName "encoder_progress", PortName "language_progress", PortName "burst", PortName "taken"
                                , PortName "write_request", PortName "best" ]
    }) #-}
{-# OPAQUE chipTop #-}
chipTop
  :: Clock System -> Reset System -> Enable System
  -> Signal System (Maybe Vision.Start) -> Signal System (Maybe Language.Start)
  -> Signal System Bool -> Signal System (Maybe Beat) -> Signal System Bool -> Signal System Bool
  -> ( Signal System Vision.Progress, Signal System Language.Progress, Signal System (Maybe Burst), Signal System Bool
     , Signal System (Maybe Write), Signal System Language.Best )
chipTop = exposeClockResetEnable $ \e l a i w v ->
  let (vision, language, Requests b t r, words') =
        chip (register Nothing e) (register Nothing l)
             (Memory (register False a) (annotate (StringAttr "max_fanout" "4" :> Nil) (register Nothing i)) (register False w) (register False v))
  in ( register (Vision.Progress Vision.Idle 0 0) vision, register (Language.Progress Language.Idle 0) language, register Nothing b
     , register False t, register Nothing r, register (repeat (repeat Nothing)) words' )

-- | Both stages for Verilator, with the memory of tools/language-simulator.cpp: no registers on the ports. The step of the
-- language decoder is 0 when idle.
{-# ANN chipSimulationTop
  (Synthesize
    { t_name   = "chip_simulation"
    , t_inputs = [ PortName "clk", PortName "rst", PortName "en", PortName "encoder_start", PortName "start"
                 , PortName "burst_accepted", PortName "incoming", PortName "write_accepted", PortName "written" ]
    , t_output = PortProduct "" [ PortName "encoder_busy", PortName "step", PortName "layer", PortName "burst", PortName "taken"
                                , PortName "write_request", PortName "best" ]
    }) #-}
{-# OPAQUE chipSimulationTop #-}
chipSimulationTop
  :: Clock System -> Reset System -> Enable System
  -> Signal System (Maybe Vision.Start) -> Signal System (Maybe Language.Start)
  -> Signal System Bool -> Signal System (Maybe Beat) -> Signal System Bool -> Signal System Bool
  -> ( Signal System Bool, Signal System Language.Step, Signal System (Unsigned 6), Signal System (Maybe Burst), Signal System Bool
     , Signal System (Maybe Write), Signal System (Vec 80 (Maybe Language.Candidate)) )
chipSimulationTop = exposeClockResetEnable $ \e l a i w v ->
  let (vision, language, Requests b t r, words') = chip e l (Memory a i w v)
  in ( (/= Vision.Idle) . Vision.step <$> vision, Language.step <$> language, Language.layer <$> language, b, t, r
     , concat <$> words' )
