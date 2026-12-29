-- | Updates and reads the state of the linear attention: one table of 128 rows and 128 columns at a time, for up to four
-- tokens one after the other. The arithmetic is in doc/state-unit.md, and in python/state.py bit for bit.
--
-- A sweep over the table takes 512 cycles. It makes the update for one token and at the same time adds up Q times state for
-- this token and K times state for the next one, so n tokens take n + 1 sweeps.
module OpenVLM.State.Unit
  ( Command(..), VectorWrite(..), ValueWrite(..), Inputs(..), Outputs(..), stateUnit, stateUnitTop
  ) where

import Clash.Prelude
import Data.Maybe (fromMaybe, isJust)
import OpenVLM.Arithmetic (delayLine, flagDelay)
import OpenVLM.State.Combiner (Purpose(..), combiner, combinerCycles)
import OpenVLM.State.Format
import OpenVLM.State.Rows (RowFactors(..), rowFactors, rowLatency)
import OpenVLM.State.Tile (Access(..), Beat(..), Sums, idleBeat, tile)

data Command = Command
  { table  :: Slot
  , inputs :: Side
  , newest :: Token    -- ^ number of tokens minus 1
  } deriving (Generic, NFDataX, Show, Eq)

-- | An element of K and of Q.
data VectorWrite = VectorWrite
  { vectorPlace :: (Side, Token, Row)
  , keyElement, queryElement :: Signed 8
  } deriving (Generic, NFDataX, Show, Eq)

data ValueWrite = ValueWrite
  { valuePlace :: (Side, Token, Quad)
  , elements   :: Vec 4 (Signed 8)
  } deriving (Generic, NFDataX, Show, Eq)

-- | While the unit works, loading may only use the other bank and the other side. Fetching always needs the bank that the
-- last command did not use.
data Inputs = Inputs
  { command     :: Maybe Command       -- ^ ignored unless ready
  , vectorWrite :: Maybe VectorWrite
  , valueWrite  :: Maybe ValueWrite
  , scalesWrite :: Maybe ((Side, Token), TokenScales)
  , rowWrite    :: Maybe ((Slot, Row), RowScale)
  , stateWrite  :: Maybe (Slot, Group, Row, Vec 32 (Signed 16))
  , fetchPlace  :: (Slot, Group, Row)
  } deriving (Generic, NFDataX, Show, Eq)

data Outputs = Outputs
  { ready   :: Bool
  , result  :: Maybe (Quad, Vec 4 (Signed 32))    -- ^ S16.16, token after token
  , fetched :: (Vec 32 (Signed 16), RowScale)     -- ^ 4 cycles after the place
  } deriving (Generic, NFDataX, Show, Eq)

-- | The step is the number of tokens that are in the state after the sweep.
type Step = Index 5

data State
  = Idle
  | Preparing Step (Index 160)     -- ^ new exponents; at the same time the results of the sweep before
  | Sweeping Step (Index 512)
  | Settling Step (Index 32)
  | Changing Step (Index 128)      -- ^ the change by the next token
  | Closing (Index 128)            -- ^ the last results
  deriving (Generic, NFDataX, Show, Eq)

stateUnit
  :: forall dom. HiddenClockResetEnable dom
  => Signal dom Inputs
  -> Signal dom Outputs
stateUnit input = Outputs <$> ready' <*> results <*> bundle (fetchedState, fetchedScale)
 where
  pipe :: NFDataX a => a -> Signal dom a -> Signal dom a
  pipe = delay

  state :: Signal dom State
  state = register Idle (next <$> state <*> (command <$> input) <*> job)
  next s c Command{newest} = case s of
    Idle | isJust c  -> Preparing 0 0
         | otherwise -> Idle
    Preparing t i | i == maxBound -> Sweeping t 0
                  | otherwise     -> Preparing t (i + 1)
    Sweeping t i | i == maxBound -> Settling t 0
                 | otherwise     -> Sweeping t (i + 1)
    Settling t i | i /= maxBound                      -> Settling t (i + 1)
                 | fromIntegral t > (extend newest :: Unsigned 3) -> Closing 0
                 | otherwise                          -> Changing t 0
    Changing t i | i == combinerCycles -> Preparing (t + 1) 0
                 | otherwise           -> Changing t (i + 1)
    Closing i | i == combinerCycles -> Idle
              | otherwise           -> Closing (i + 1)

  ready' = (== Idle) <$> state
  job = pipe (Command 0 0 0) ((\r c old -> if r then fromMaybe old c else old) <$> ready' <*> (command <$> input) <*> job)
  tableInUse = table <$> job
  side = inputs <$> job
  bankInUse = msb <$> tableInUse

  step = register 0 ((\s old -> case s of { Idle -> 0; Preparing t _ -> t; _ -> old }) <$> state <*> step) :: Signal dom Step
  tokenAfter, tokenBefore :: Signal dom Token
  tokenAfter = pipe 0 (fromIntegral <$> step)                         -- its change comes next
  tokenBefore = pipe 0 ((\t -> fromIntegral t - 1) <$> step)          -- already in the state after this sweep

  -- Vectors and scales of the tokens.
  keyToken = (\case { Preparing _ _ -> True; _ -> False }) <$> state   -- preparing needs K of the token to be added
  vectorRow = (\case { Preparing _ i -> truncateB (fromIntegral i - 4 :: Unsigned 8); Sweeping _ i -> truncateB (fromIntegral i :: Unsigned 9); _ -> 0 }) <$> state :: Signal dom Row
  vectorAddress s t r = bitCoerce (s, t, r) :: Unsigned 10
  vectorMemory element at' = pipe 0 (blockRam (replicate d1024 0) at' ((\Inputs{vectorWrite} -> written <$> vectorWrite) <$> input))
   where written w = let (s, t, r) = vectorPlace w in (vectorAddress s t r, element w)
  keys, queries :: Signal dom (Signed 8)
  keys = vectorMemory keyElement (vectorAddress <$> side <*> mux keyToken tokenBefore tokenAfter <*> vectorRow)
  queries = vectorMemory queryElement (vectorAddress <$> side <*> tokenBefore <*> vectorRow)

  scaleMemory t = pipe (TokenScales far far far 0) (asyncRam d8 ((\s n -> bitCoerce (s, n) :: Unsigned 3) <$> side <*> t)
                                                    ((\Inputs{scalesWrite} -> (\(p, v) -> (bitCoerce p, v)) <$> scalesWrite) <$> input))
  far = Factor 0 100
  scalesAfter = scaleMemory tokenAfter
  scalesBefore = scaleMemory tokenBefore

  -- Exponents and lengths of the rows, one memory for each bank.
  rowPlace (s, r) = bitCoerce (truncateB s :: Unsigned 3, r) :: Unsigned 10
  rowBanks = map rowBank (0 :> 1 :> Nil) :: Vec 2 (Signal dom RowScale)
  rowBank b = pipe (RowScale 0 0) (blockRamU NoClearOnReset (SNat @1024) (const (errorX "row scale not written")) readPlace write)
   where
    readPlace = (\s r Inputs{fetchPlace = (s', _, r')} -> rowPlace (if msb s == b then (s, r) else (s', r'))) <$> tableInUse <*> vectorRow <*> input
    write = (\own Inputs{rowWrite} -> case (own, rowWrite) of
      (Just (p@(s, _), v), _) | msb s == b -> Just (rowPlace p, v)
      (_, Just (p@(s, _), v)) | msb s == b -> Just (rowPlace p, v)
      _ -> Nothing) <$> ownRow <*> input
  bankOf used v = if used == (0 :: Bit) then v !! (0 :: Index 2) else v !! (1 :: Index 2)
  rowScales = bankOf <$> bankInUse <*> bundle rowBanks
  fetchedScale = pipe (RowScale 0 0) (pipe (RowScale 0 0) (bankOf <$> (complement <$> bankInUse) <*> bundle rowBanks))

  -- Preparing: 4 cycles until the number of the token has settled, 2 for the memories, then the factors of each row.
  preparing = (\case { Preparing _ i | i >= 4 && i < 132 -> Just (truncateB (fromIntegral i - 4 :: Unsigned 8)); _ -> Nothing }) <$> state :: Signal dom (Maybe Row)
  factors = rowFactors ((/= 0) <$> step) (decay <$> scalesBefore) change rowScales keys
  prepared = foldl (\s _ -> register Nothing s) preparing (replicate (addSNat d2 rowLatency) ())
  factorMemory :: Signal dom Row -> Signal dom RowFactors
  factorMemory r = pipe (RowFactors 0 0 0) (asyncRam d128 r ((\p f -> (, f) <$> p) <$> prepared <*> factors))
  lowest = register maxBound ((\s p f old -> case s of { Preparing _ 0 -> maxBound; _ -> if isJust p then min old (newPower f) else old })
                              <$> state <*> prepared <*> factors <*> lowest)
  -- The results of the last sweep still need its exponent while the next one is prepared.
  sumPower = pipe 0 ((\s new old -> case s of { Sweeping _ _ -> new; _ -> old }) <$> state <*> lowest <*> sumPower)

  -- Sweeping, group after group. Relative to the state: factors after 1 cycle, K and Q after 2, the first tile after 1.
  sweep = (\case { Sweeping _ i -> Just (bitCoerce (fromIntegral i :: Unsigned 9)); _ -> Nothing }) <$> state :: Signal dom (Maybe (Group, Row))
  rowFactor = factorMemory (maybe 0 snd <$> sweep)
  distance = pipe 0 ((\f e -> fromIntegral (min 31 (resize (newPower f) - resize e :: Signed 8))) <$> rowFactor <*> lowest) :: Signal dom (Unsigned 6)
  aligned x = delayLine d4 0 (lowered ((\v -> resize v `shiftL` 16 :: Signed 25) <$> x) distance) :: Signal dom (Signed 25)
  beats = beatFrom <$> pipe Nothing sweep <*> tableInUse <*> delayLine d3 0 (keepFactor <$> rowFactor) <*> delayLine d4 0 (addFactor <$> rowFactor)
                   <*> aligned keys <*> aligned queries
  beatFrom p s k a = Beat (isJust p) s (maybe 0 fst p) (maybe 0 snd p) k a

  access = pipe (Access Nothing (0, 0, 0)) . fmap (\Inputs{fetchPlace} -> Access Nothing fetchPlace) $ input
  stores = pipe Nothing (stateWrite <$> input)
  (fetchedParts, tileBits, tileSums) = unzip3 (zipWith tileAt indicesI (iterateI (pipe idleBeat) beats))
  tileAt i = tile bankInUse ((\a w -> a { store = part <$> w }) <$> access <*> stores) (changeOf <$> pipe Nothing changes)
   where
    part (s, g, r, v) = (s, g, r, (unconcat d4 v :: Vec 8 (Vec 4 (Signed 16))) !! i)
    changeOf c = case c of
      Just (q, v) | let (g, x) = bitCoerce q :: (Group, Unsigned 3), x == fromIntegral i -> Just (g, v)
      _ -> Nothing

  fetchedState = concat <$> bundle fetchedParts

  -- Lengths of the new rows: the magnitude bits of all tiles come together on the way through the chip.
  allBits = foldl (\before b -> pipe 0 ((.|.) <$> before <*> b)) (pure 0) tileBits
  finished = foldl (\s _ -> register Nothing s) sweep (replicate d18 ())
  rowBits = pipe 0 ((\p b old -> if maybe 0 fst p == 0 then b else old .|. b) <$> finished <*> allBits <*> asyncRam d128 (maybe 0 snd <$> finished) bitsWrite)
  bitsWrite = (\p b -> (\(_, r) -> (r, b)) <$> p) <$> register Nothing finished <*> rowBits
  ownRow = register Nothing (closed <$> register Nothing finished <*> tableInUse <*> rowBits <*> delayLine d18 0 (newPower <$> rowFactor))
  closed p s b e = case p of
    Just (3, r) -> Just ((s, r), RowScale e (truncateB (lengthOf b)))
    _           -> Nothing

  -- The sums of the tiles are complete one tile after the other, 11 cycles after the last row of a group.
  complete = foldl (\s _ -> register Nothing s) ((\case { Just (g, 127) -> Just g; _ -> Nothing }) <$> sweep) (replicate d11 ())
  collecting = register Nothing ((\c old -> case (c, old) of
    (Just g, _) -> Just (g, 0)
    (_, Just (g, x)) | x < 7 -> Just (g, x + 1 :: Unsigned 3)
    _ -> Nothing) <$> complete <*> collecting)
  -- One register in the way, then two steps of selection.
  kept = pipe (repeat (repeat (repeat 0))) (bundle tileSums) :: Signal dom (Vec 8 Sums)
  halves = pipe (repeat (repeat (repeat 0))) ((\c v -> map (\four -> four !! (maybe 0 (truncateB . snd) c :: Unsigned 2)) (unconcat d4 v)) <$> collecting <*> kept) :: Signal dom (Vec 2 Sums)
  picked = pipe (repeat (repeat 0)) ((\c v -> v !! maybe 0 (msb . snd) c) <$> register Nothing collecting <*> halves)
  pickedPlace = fmap (\(g, x) -> bitCoerce (g, x) :: Quad) <$> register Nothing (register Nothing collecting)

  sumMemory :: Index 2 -> (Signal dom (Vec 4 (Signed 48)), Signal dom Length)
  sumMemory n = (asyncRam d32 (pipe 0 sumPlace) ((\p v -> (, v !! n) <$> p) <$> pickedPlace <*> picked), pipe 0 (lengthOf <$> longest))
   where
    longest = register 0 ((\s p b old -> case s of { Sweeping _ 0 -> 0; _ -> if p then old .|. b else old })
                          <$> state <*> flagDelay d1 (isJust <$> pickedPlace) <*> pipe 0 ((\v -> fold (.|.) (map magnitudeBits (v !! n))) <$> picked) <*> longest) :: Signal dom (BitVector 47)
  (keySums, keyLength) = sumMemory 0
  (querySums, queryLength) = sumMemory 1

  -- The change uses the sums with K of the token after this sweep, the results those with Q of the token before.
  start = register Nothing ((\s t -> case s of
    Changing _ 0             -> Just ForChange
    Preparing _ 4 | t > 1    -> Just ForOutput
    Closing 0                -> Just ForOutput
    _                        -> Nothing) <$> state <*> step)
  forChange = (\case { Changing _ _ -> True; _ -> False }) <$> state
  -- While the next sweep is prepared, the step has already moved on.
  resultToken = pipe 0 ((\s t -> case s of { Preparing _ _ -> fromIntegral t - 2; _ -> fromIntegral t - 1 }) <$> state <*> step)
  resultScales = scaleMemory resultToken
  sumBy = pipe far (mux forChange (sumFactor <$> scalesAfter) (outputFactor <$> resultScales))
  (sumPlace, changes, results, change) = combiner start sumBy (valueFactor <$> scalesAfter) (resize <$> sumPower)
    (mux forChange keyLength queryLength) (mux forChange keySums querySums) values
  values = blockRam (replicate d256 (repeat 0)) (bitCoerce <$> bundle (side, tokenAfter, sumPlace) :: Signal dom (Unsigned 8))
                    ((\Inputs{valueWrite} -> (\ValueWrite{..} -> (bitCoerce valuePlace, elements)) <$> valueWrite) <$> input)

{-# ANN stateUnitTop
  (Synthesize
    { t_name   = "state_unit"
    , t_inputs = [ PortName "clk", PortName "rst", PortName "en", PortName "inputs" ]
    , t_output = PortName "outputs"
    }) #-}
{-# OPAQUE stateUnitTop #-}
-- | Registers around the unit, so that its ports do not limit the clock.
stateUnitTop
  :: Clock System -> Reset System -> Enable System
  -> Signal System Inputs
  -> Signal System Outputs
stateUnitTop = exposeClockResetEnable $ \input ->
  register (Outputs False Nothing (repeat 0, RowScale 0 0)) (stateUnit (register quiet input))
 where quiet = Inputs Nothing Nothing Nothing Nothing Nothing Nothing (0, 0, 0)
