-- | The calculating blocks that both sequencers use: the matrix engine with the store of its INT8 inputs, the attention unit, the
-- conversion to INT8 and the vector unit. A sequencer gives their inputs and takes their outputs, one record of each per cycle; so
-- one set of blocks can serve the encoder and the language decoder in turn, with a multiplexer on the inputs.
module OpenVLM.Blocks
  ( Inputs(..), Outputs(..), blocks, resting
  ) where

import Clash.Annotations.SynthesisAttributes (Attr(StringAttr), annotate)
import Clash.Prelude
import OpenVLM.Attention.Scores (HeadSize(..), QueryScale)
import OpenVLM.Attention.Unit (HeadBeat, attention)
import qualified OpenVLM.Attention.Unit as Attention
import OpenVLM.Converter (converter)
import qualified OpenVLM.Converter as Converter
import OpenVLM.Vision.VectorUnit (vectorUnit)
import qualified OpenVLM.Vision.VectorUnit as Vector
import OpenVLM.Engine (Beat, Block, Mode(..), Results, Row(..), engine)
import qualified OpenVLM.Engine as Engine

-- | What the blocks receive in one cycle, as the blocks themselves describe it.
data Inputs = Inputs
  { row         :: Row                    -- ^ engine: the shape of the rows
  , beats       :: Maybe Beat             -- ^ engine: weights, or K for Q times K
  , vectorRead  :: Unsigned 7             -- ^ store: the block the engine gets in the next cycle
  , vectorWrite :: Maybe (Unsigned 2, Bit, Unsigned 7, Vec 64 (Signed 8))   -- ^ store: lane, half, block and its values
  , attending   :: Maybe Bit              -- ^ engine: Q times K, which half of a block it uses; a cycle before the read
  , mantissas   :: Vec 4 (Unsigned 16)    -- ^ engine: of the scales of that block
  , amounts     :: Vec 4 (Unsigned 6)     -- ^ engine: how far the sums are shifted right
  , headSize    :: HeadSize               -- ^ attention
  , queries     :: Vec 4 QueryScale       -- ^ attention: the scales of the four queries
  , headBeat    :: Maybe HeadBeat         -- ^ attention: K and V
  , toConverter :: Maybe Converter.Group
  , toVectors   :: Maybe Vector.Group     -- ^ vector unit
  } deriving (Generic, NFDataX, Show)

-- | What the blocks give in one cycle.
data Outputs = Outputs
  { request   :: Block                    -- ^ engine: the block of vectors it wants next
  , results   :: Results                  -- ^ engine
  , attended  :: Attention.Outputs
  , small     :: Maybe (Vec 4 (Signed 8)) -- ^ converter: the values in INT8
  , scales    :: Maybe Converter.Scale    -- ^ converter: the scale of each block
  , squares   :: Maybe (Unsigned 22)      -- ^ converter: the sums of the squares
  , vectorOut :: Vector.Outputs
  , stored    :: Vec 4 (Vec 128 (Signed 8)) -- ^ store: the block of each lane that was read
  } deriving (Generic, NFDataX, Show)

-- | The inputs of blocks that nobody drives.
resting :: Inputs
resting = Inputs (Row Weights 1 8) Nothing 0 Nothing Nothing (repeat 0) (repeat 0) Elements64 (repeat (0, 0)) Nothing Nothing Nothing

blocks :: HiddenClockResetEnable dom => Signal dom Inputs -> Signal dom Outputs
blocks inputs = Outputs <$> request' <*> results' <*> attended' <*> small' <*> scales' <*> squares' <*> vectorOut' <*> stored'
 where
  (request', results') = engine (row <$> inputs) (beats <$> inputs) vectors' (mantissas <$> inputs) (amounts <$> inputs)
  attended' = attention (headSize <$> inputs) (queries <$> inputs) (headBeat <$> inputs) (Engine.sums <$> results')
  (small', scales', squares') = converter (toConverter <$> inputs)
  vectorOut' = vectorUnit (toVectors <$> inputs)

  -- The INT8 inputs of the engine: for each lane two halves of 64 values per block of 128. The encoder uses 32 blocks, the
  -- language decoder 72. Q times K takes four queries: one half of the blocks of lanes 0 and 1, and of lanes 2 and 3.
  halves = map (\n -> map (\h -> blockRam (replicate d72 (repeat 0)) (vectorRead <$> inputs)
                   ((\w -> w >>= \(l, h', a, v) -> if l == fromIntegral n && h' == h then Just (a, v) else Nothing) <$> landing))
                   (0 :> 1 :> Nil)) (indicesI :: Vec 4 (Index 4))
  landing = register Nothing (vectorWrite <$> inputs)
  stored' = bundle (map (\hs -> (++) <$> head hs <*> last hs) halves)
  -- In a register, and copied by Vivado: it chooses between 5,120 bits.
  attendingLate = annotate (StringAttr "max_fanout" "64" :> Nil) (register Nothing (attending <$> inputs))
  vectors' = (\a vs -> case a of
      Nothing -> unconcat d2 vs
      Just h -> let part v = if h == 0 then takeI v else dropI v :: Vec 64 (Signed 8)
                    pair x y = part (vs !! (x :: Index 4)) ++ part (vs !! (y :: Index 4))
                in (pair 0 1 :> repeat 0 :> Nil) :> (pair 2 3 :> repeat 0 :> Nil) :> Nil)
    <$> attendingLate <*> stored'
