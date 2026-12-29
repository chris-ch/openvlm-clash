-- | The short convolution of linear attention, four channels per cycle: each value and the three before it, times four weights
-- of its channel, shifted back to S16.16. SiLU follows in the vector unit.
-- The arithmetic is in doc/language.md, and in python/language.py bit for bit.
--
-- The three values before come with the value: they belong to the state of the layer, which the sequencer keeps.
module OpenVLM.Language.Convolution
  ( Window(..), convolution, ConvolutionCycles, convolutionTop
  ) where

import Clash.Prelude
import Data.Maybe (fromMaybe, isJust)
import OpenVLM.Arithmetic (flagDelay, saturated, wideProduct)

-- | Four channels.
data Window = Window
  { values  :: Vec 4 (Vec 4 (Signed 32))   -- ^ S16.16, for each channel the oldest first and the value itself last
  , weights :: Vec 4 (Vec 4 (Signed 16))   -- ^ S4.12, in the same order
  } deriving (Generic, NFDataX, Show, Eq)

-- | From a window to its four results.
type ConvolutionCycles = 7

-- | One window per cycle.
{-# OPAQUE convolution #-}
convolution :: forall dom. HiddenClockResetEnable dom => Signal dom (Maybe Window) -> Signal dom (Maybe (Vec 4 (Signed 32)))
convolution input = (\v y -> if v then Just y else Nothing) <$> flagDelay (SNat @ConvolutionCycles) (isJust <$> input) <*> results7
 where
  pipe :: NFDataX a => a -> Signal dom a -> Signal dom a
  pipe = delay

  window0 = fromMaybe (Window (repeat (repeat 0)) (repeat (repeat 0))) <$> input
  -- A number at the end of a name is the cycle after the input. 4 cycles for the products of 32 x 16 bits, each in two DSP
  -- slices, split by hand ('wideProduct').
  products4 = bundle (zipWith (\vs ws -> bundle (zipWith (wideProduct 0) (unbundle vs) (unbundle ws)))
                              (unbundle (values <$> window0)) (unbundle (weights <$> window0)))
    :: Signal dom (Vec 4 (Vec 4 (Signed 48)))
  pairs5 = pipe (repeat (repeat 0)) (map (\p -> zipWith (\a b -> resize a + resize b) (takeI p) (dropI p)) <$> products4)
    :: Signal dom (Vec 4 (Vec 2 (Signed 49)))
  totals6 = pipe (repeat 0) (map (\p -> resize (head p) + resize (last p)) <$> pairs5) :: Signal dom (Vec 4 (Signed 50))
  results7 = pipe (repeat 0) (map (\t -> saturated ((t + 2048) `shiftR` 12)) <$> totals6)

-- | For measuring area and speed.
{-# ANN convolutionTop
  (Synthesize
    { t_name   = "convolution"
    , t_inputs = [ PortName "clk", PortName "rst", PortName "en", PortName "window" ]
    , t_output = PortName "results"
    }) #-}
{-# OPAQUE convolutionTop #-}
convolutionTop
  :: Clock System -> Reset System -> Enable System
  -> Signal System (Maybe Window)
  -> Signal System (Maybe (Vec 4 (Signed 32)))
convolutionTop = exposeClockResetEnable $ \w -> register Nothing (convolution (register Nothing w))
