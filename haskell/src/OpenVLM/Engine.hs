-- | The matrix engine: multiplies rows arriving from memory by INT8 vectors held on the chip, for four positions at once.
-- It serves the vision encoder and the language decoder. The arithmetic is in doc/encoder.md, and in python/encoder.py bit for bit.
--
-- The multipliers and adder trees are those of openllm-clash. Different from its engine: every 128 elements of a vector have
-- a scale of their own, which is applied before the blocks are added up, and every row has a bias.
--
-- One beat of 512 bits per cycle, element 0 in the lowest bits:
--
-- * 'Weights': a row begins with beats of 64 scales, one for every 32 weights, and its bias right behind the last scale. Then
--   come 128 weights per beat.
-- * 'KeyQuery': 64 elements of K per beat, for four queries at once.
module OpenVLM.Engine
  ( Mode(..), Row(..), Beat, Block, Vectors, Results(..), SumCycles, ResultCycles, engine, matrixEngineTop
  ) where

import Clash.Annotations.SynthesisAttributes (Attr(StringAttr), annotate)
import Clash.Prelude
import Data.Maybe (fromMaybe, isJust)
import OpenLLM.Arithmetic (delayLine, flagDelay, roundingShifter, saturated)
import OpenLLM.Engine.Lane (Control(..), idle, lanePair)

data Mode = Weights | KeyQuery
  deriving (Generic, NFDataX, Show, Eq)

type Beat = BitVector 512

-- | Number of a block of 128 elements. The longest rows, 9,216 elements, have 72.
type Block = Unsigned 7

-- | The shape of the rows. Must not change while a row is in progress.
data Row = Row
  { mode       :: Mode
  , scaleBeats :: Unsigned 3  -- ^ enough for a scale for every 32 weights and 4 bytes of bias; 0 for 'KeyQuery'
  , dataBeats  :: Block       -- ^ at least 1
  } deriving (Generic, NFDataX, Show, Eq)

-- | Two pairs of positions, 128 elements of each. 'KeyQuery' uses only the first of each pair: 64 elements of one query, then
-- 64 of another.
type Vectors = Vec 2 (Vec 2 (Vec 128 (Signed 8)))

data Results = Results
  { sums    :: Maybe (Vec 4 (Signed 48))  -- ^ Q times K of the four queries, for 'KeyQuery' only
  , outputs :: Maybe (Vec 4 (Signed 32))  -- ^ rows times vectors plus bias, S16.16, for 'Weights' only
  } deriving (Generic, NFDataX, Show, Eq)

-- | From the last beat of a row until its sums, and until its outputs.
type SumCycles = 16
type ResultCycles = SumCycles + 5

{-# OPAQUE engine #-}
engine
  :: forall dom. HiddenClockResetEnable dom
  => Signal dom Row
  -> Signal dom (Maybe Beat)
  -> Signal dom Vectors                 -- ^ one cycle after their block was requested
  -> Signal dom (Vec 4 (Unsigned 16))   -- ^ mantissas of the scales of that block, also one cycle after the request
  -> Signal dom (Vec 4 (Unsigned 6))    -- ^ how far the sums of each position are shifted right; constant like 'Row'
  -> ( Signal dom Block                 -- ^ request
     , Signal dom Results )
engine row beats vectors mantissas amounts = (block, Results <$> sums' <*> outputs')
 where
  pipe :: NFDataX a => a -> Signal dom a -> Signal dom a
  pipe = delay

  -- A number at the end of a name is the cycle after the beat.
  place :: Signal dom (Unsigned 3, Block)
  place = register (0, 0) (following <$> row <*> beats <*> place)
  following Row{scaleBeats, dataBeats} b (s, n)
    | not (isJust b)       = (s, n)
    | s < scaleBeats       = (s + 1, n)
    | n + 1 == dataBeats   = (0, 0)
    | otherwise            = (s, n + 1)
  block = snd <$> place
  inScales = (\Row{scaleBeats} (s, _) -> s < scaleBeats) <$> row <*> place
  isWeights = (== Weights) . mode <$> row

  valid0 = (\b s -> isJust b && not s) <$> beats <*> inScales
  first0 = (== 0) <$> block
  final0 = (\Row{dataBeats} n -> n + 1 == dataBeats) <$> row <*> block
  beat1 = pipe 0 (fromMaybe 0 <$> beats)

  -- The scales of the current row, in words of four: word n belongs to block n, and the word behind the last one is the bias.
  words' :: Beat -> Vec 16 (BitVector 32)
  words' = reverse . unpack
  scaleBeat1 = pipe 0 (asyncRam d8 ((\n -> truncateB (n `shiftR` 4) :: Unsigned 3) <$> block)
                                   ((\b s (i, _) -> if s then (i, ) <$> b else Nothing) <$> beats <*> inScales <*> place))
  word1 = (\b n -> words' b !! (truncateB n :: Unsigned 4)) <$> scaleBeat1 <*> pipe 0 block
  bias1 :: Signal dom (Signed 32)
  bias1 = pipe 0 ((\Row{dataBeats} b s (i, _) old -> case b of
    Just v | s && i == truncateB (dataBeats `shiftR` 4) -> unpack (words' v !! (truncateB dataBeats :: Unsigned 4))
    _ -> old) <$> row <*> beats <*> inScales <*> place <*> bias1)

  -- 8-bit elements of K are split into halves of 4 bits, with scales that put them together again.
  operands2 :: Signal dom (Vec 128 (Signed 5))
  operands2 = pipe (repeat 0) (arranged <$> weights1 <*> beat1)
  arranged weights b
    | weights   = map (\w -> extend (unpack w :: Signed 4)) (reverse (unpack b) :: Vec 128 (BitVector 4))
    | otherwise = map (\k -> extend (unpack (slice d7 d4 k) :: Signed 4)) keys ++ map (\k -> unpack (0 ++# slice d3 d0 k)) keys
   where keys = reverse (unpack b) :: Vec 64 (BitVector 8)
  scales2 :: Signal dom (Vec 4 (Unsigned 8))
  scales2 = pipe (repeat 0) ((\weights w -> if weights then reverse (unpack w) else 16 :> 16 :> 1 :> 1 :> Nil) <$> weights1 <*> word1)
  vectors2 = pipe (repeat (repeat (repeat 0))) ((\weights v -> if weights then v else map queries v) <$> weights1 <*> vectors)
  -- The mode of the beat before, in a register of its own that Vivado copies: it chooses between more than 4,096 bits. The row
  -- does not change right after a beat.
  weights1 = annotate (StringAttr "max_fanout" "64" :> Nil) (register True isWeights)
  queries pair = let (a, b) = splitAt d64 (head pair) in (a ++ a) :> (b ++ b) :> Nil

  -- Every beat is a sum of its own for the lanes, ready 11 cycles later.
  control2 = register idle (register idle ((\v -> if v then Control True True True else idle) <$> valid0))
  blockSums13 :: Signal dom (Vec 4 (Signed 26))
  blockSums13 = map (maybe 0 truncateB) . concat <$> bundle (map (\n -> bundle (lanePair control2 operands2 (unbundle ((!! n) <$> vectors2)) scales2)) (0 :> 1 :> Nil :: Vec 2 (Index 2)))

  -- Each position multiplies the sum of a block by its mantissa and adds it up, in one DSP slice.
  mantissas13 = delayLine d12 (repeat 0) mantissas
  valid15 = flagDelay d15 valid0
  first15 = delayLine d15 False first0
  totals16 :: Signal dom (Vec 4 (Signed 48))
  totals16 = bundle (zipWith total (unbundle blockSums13) (unbundle mantissas13))
  total s m = accumulator
   where
    a14 = pipe 0 s
    b14 = pipe 0 ((\w x -> if w then bitCoerce (0 :: Bit, x) else 1) <$> isWeights <*> m) :: Signal dom (Signed 17)
    product15 = pipe 0 (mul <$> a14 <*> b14) :: Signal dom (Signed 43)
    accumulator = pipe 0 ((\v f p old -> if not v then old else if f then resize p else old + resize p)
                          <$> valid15 <*> first15 <*> product15 <*> accumulator) :: Signal dom (Signed 48)
  done16 = register False ((&&) <$> valid15 <*> delayLine d15 False final0)
  sums' = (\ok w t -> if ok && not w then Just t else Nothing) <$> done16 <*> isWeights <*> totals16

  -- Behind the sums: 3 cycles to shift, 1 for the bias, 1 to clip.
  shifted19 = traverse (\(t, n) -> roundingShifter (resize <$> t :: Signal dom (Signed 50)) n) (zip (unbundle totals16) (unbundle amounts)) :: Signal dom (Vec 4 (Signed 33))
  bias19 = delayLine d18 0 bias1
  plus20 = pipe (repeat 0) ((\t b -> map (`add` b) t) <$> shifted19 <*> bias19) :: Signal dom (Vec 4 (Signed 34))
  clipped21 = pipe (repeat 0) (map saturated <$> plus20)
  outputs' = (\ok x -> if ok then Just x else Nothing) <$> flagDelay (SNat @(ResultCycles - SumCycles)) ((&&) <$> done16 <*> isWeights) <*> clipped21

-- | With the memories for four vectors and their mantissas, for measuring area and speed.
{-# ANN matrixEngineTop
  (Synthesize
    { t_name   = "matrix_engine"
    , t_inputs = [ PortName "clk", PortName "rst", PortName "en", PortName "row", PortName "amounts", PortName "beat"
                 , PortName "vector_write", PortName "mantissa_write" ]
    , t_output = PortName "results"
    }) #-}
{-# OPAQUE matrixEngineTop #-}
matrixEngineTop
  :: Clock System -> Reset System -> Enable System
  -> Signal System Row
  -> Signal System (Vec 4 (Unsigned 6))
  -> Signal System (Maybe Beat)
  -> Signal System (Maybe (Index 4, Block, Vec 128 (Signed 8)))
  -> Signal System (Maybe (Index 4, Block, Unsigned 16))
  -> Signal System Results
matrixEngineTop = exposeClockResetEnable $ \row amounts beat vectorWrite mantissaWrite ->
  let vectors = bundle (map memory indicesI)
      memory i = blockRam (replicate d128 (repeat 0)) request (register Nothing (entryOf i <$> vectorWrite))
      mantissas = bundle (map small indicesI)
      small i = delay 0 (asyncRam d128 request (register Nothing (entryOf i <$> mantissaWrite)))
      entryOf i w = case w of { Just (n, a, v) | n == i -> Just (a, v); _ -> Nothing }
      (request, results) = engine (register (Row Weights 1 8) row) (register Nothing beat) (unconcat d2 <$> vectors) mantissas
                                  (register (repeat 0) amounts)
  in register (Results Nothing Nothing) results
