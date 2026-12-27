-- | Attention of four queries of one head to all positions. First all K vectors come, then all V vectors, 64 elements per cycle.
-- The arithmetic is in doc/encoder.md, and in python/encoder.py bit for bit.
--
-- The engine is outside, because it also multiplies weights.
module OpenVLM.Attention.Unit
  ( HeadBeat(..), Outputs(..), attention, attentionTop
  ) where

import Clash.Prelude
import Data.Maybe (fromMaybe, isJust)
import OpenLLM.Arithmetic (delayLine, flagDelay)
import OpenVLM.Attention.Scores
import OpenVLM.Attention.ValueSum (ValueBeat(..), valueSum)
import OpenVLM.Engine (Beat, SumCycles)

-- | 64 elements of a K or V vector. The four beats of a vector of 256 follow each other with the same scale.
data HeadBeat = HeadBeat
  { keyScale :: KeyScale
  , part     :: Beat       -- ^ INT8, element 0 in the lowest bits
  } deriving (Generic, NFDataX, Show, Eq)

data Outputs = Outputs
  { ready   :: Bool                                    -- ^ input is ignored otherwise
  , keys    :: Maybe Beat                              -- ^ for the engine, in the same cycle
  , results :: Maybe (Unsigned 8, Vec 4 (Signed 32))   -- ^ element by element for the four queries, S16.16
  } deriving (Generic, NFDataX, Show, Eq)

data Phase = Keys | Scoring | Values
  deriving (Generic, NFDataX, Show, Eq)

-- | The queries in the engine and their scales must stay the same from the first K beat until the unit is ready for V. The
-- next K may follow right after the last V, while the results are still on their way. Positions: a multiple of four for heads of
-- 64; any number for heads of 256. Causal attention of the language decoder needs nothing more: a round of four queries of one position
-- gets K and V only up to that position.
{-# OPAQUE attention #-}
attention
  :: forall dom. HiddenClockResetEnable dom
  => Signal dom HeadSize
  -> Signal dom (Vec 4 QueryScale)
  -> Signal dom (Maybe HeadBeat)
  -> Signal dom (Maybe (Vec 4 (Signed 48)))   -- ^ sums of the engine, 'SumCycles' after the last beat of a K vector
  -> Signal dom Outputs
attention size queries input sums = Outputs <$> ready' <*> keys' <*> results'
 where
  ready' = (\p s -> p == Keys || (p == Values && s)) <$> phase <*> summing
  beat = mux ready' input (pure Nothing)
  now = fromMaybe (HeadBeat noScale 0) <$> beat

  quarter = register 0 ((\b s q -> if isJust b && s == Elements256 then q + 1 else q) <$> beat <*> size <*> quarter) :: Signal dom (Unsigned 2)
  vectorEnd = (\b s q -> isJust b && (s == Elements64 || q == maxBound)) <$> beat <*> size <*> quarter
  final = (&&) <$> vectorEnd <*> (newest . keyScale <$> now)

  phase = register Keys ((\p f c -> case p of
    Keys | f    -> Scoring
    Scoring | c -> Values
    Values | f  -> Keys
    _           -> p) <$> phase <*> final <*> complete)
  keys' = (\p b -> if p == Keys then part <$> b else Nothing) <$> phase <*> beat

  -- The scale of a K vector waits for its sums.
  scored = (\k s -> (k, ) <$> s) <$> delayLine (SNat @SumCycles) noScale (keyScale <$> now) <*> sums
  place = register 0 ((\p e i -> if p /= Values then 0 else if e then i + 1 else i) <$> phase <*> vectorEnd <*> place) :: Signal dom Position
  (complete, exponentials') = scores size queries scored place

  -- V waits for its exponentials.
  arrives = flagDelay (SNat @ReadCycles) ((\p b -> p == Values && isJust b) <$> phase <*> beat)
  (summing, results') = valueSum size ((\a e (HeadBeat s v) -> if a then Just (ValueBeat e s v) else Nothing)
                                       <$> arrives <*> exponentials' <*> delayLine (SNat @ReadCycles) (HeadBeat noScale 0) now)

-- | For measuring area and speed, without the engine.
{-# ANN attentionTop
  (Synthesize
    { t_name   = "attention"
    , t_inputs = [ PortName "clk", PortName "rst", PortName "en", PortName "size", PortName "queries", PortName "beat", PortName "sums" ]
    , t_output = PortName "outputs"
    }) #-}
{-# OPAQUE attentionTop #-}
attentionTop
  :: Clock System -> Reset System -> Enable System
  -> Signal System HeadSize
  -> Signal System (Vec 4 QueryScale)
  -> Signal System (Maybe HeadBeat)
  -> Signal System (Maybe (Vec 4 (Signed 48)))
  -> Signal System Outputs
attentionTop = exposeClockResetEnable $ \size queries beat sums ->
  register (Outputs False Nothing Nothing) (attention (register Elements64 size) (register (repeat (0, 0)) queries) (register Nothing beat) (register Nothing sums))
