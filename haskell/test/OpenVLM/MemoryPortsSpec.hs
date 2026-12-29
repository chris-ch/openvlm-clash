-- Copied from openllm-clash, commit 425b9d6 (branch split-multipliers), haskell/test/OpenLLM/BoardSpec.hs (its part on the memory ports), under the MIT licence:
-- Copyright (c) 2025-2026 Christophe Alexandre. Changed here: the module names, the types of the requests, which are OpenVLM.Memory's,
-- and the two windows of memory: bursts anywhere, which cross pages and the end of the upper window.
module OpenVLM.MemoryPortsSpec (spec) where

import Clash.Prelude hiding (generate)
import Data.Maybe (catMaybes, isJust)
import OpenVLM.Board.Axi
import OpenVLM.Board.MemoryPorts
import OpenVLM.Engine (Beat)
import OpenVLM.Memory (Burst(..), Memory(..), Requests(..), Write(..))
import Test.Hspec
import Test.QuickCheck (Gen, arbitraryBoundedIntegral, choose, generate, vectorOf)
import qualified Prelude as P

-- | One AXI port of the memory. It stops the test with an error when the design breaks a rule of AXI.
data Port = Port
  { reading  :: [(Int, Integer, Int)]          -- ^ cycles to wait, next address, beats left
  , shown    :: Maybe (BitVector 128, Bool)
  , places   :: [Integer]                      -- ^ write addresses without data
  , parts    :: [(BitVector 128, BitVector 16, Bool)]
  , answers  :: [Int]                          -- ^ cycles until each write is answered
  , stored   :: [(Integer, BitVector 128, BitVector 16)]
  , ready    :: (Bool, Bool, Bool)             -- ^ for a read address, a write address, write data
  , refused  :: (Maybe (Unsigned 40, Unsigned 8), Maybe (Unsigned 40), Maybe (BitVector 128, BitVector 16, Bool))
    -- ^ must still be offered
  , dice     :: Int
  }

instance NFDataX Port where
  deepErrorX = errorX
  hasUndefined = const False
  ensureSpine = id
  rnfX = const ()

-- | The content of the memory follows from the address.
contentOf :: Integer -> BitVector 128
contentOf a = P.fromInteger (a * 0x9E3779B97F4A7C15F39CC0605CEDC835 + 77)

-- | Latency, and whether to pause and answer later at random.
nextPort :: Int -> Bool -> Port -> MasterOut -> Port
nextPort latency pauses Port{..} m
  | isJust r && r /= ar || isJust a && a /= aw || isJust d && d /= w = error "a request changed before it was accepted"
  | arvalid m && crosses (araddr m) (arlen m) || awvalid m && crosses (awaddr m) (awlen m) = error "burst crosses 4 KiB or is not aligned"
  | arvalid m && (arsize m, arburst m) /= (4, 1) || awvalid m && (awsize m, awburst m, awlen m) /= (4, 1, 3) = error "wrong kind of burst"
  | not (rready m && bready m) = error "the memory has to wait"
  | P.or [l /= (i == (3 :: Int)) | (i, (_, _, l)) <- P.zip [0 ..] four] = error "wrong end of a write"
  | otherwise = dice' `seq` Port
      { reading = reading' P.++ [(latency + extra, toInteger (araddr m), P.fromIntegral (arlen m) + 1) | arvalid m && okR]
      , shown = shown', places = P.drop written places', parts = P.drop (4 * written) parts'
      , answers = waiting P.++ P.replicate written (latency + extra)
      , stored = stored P.++ [(at' + 16 * i, v, s) | written == 1, at' <- P.take 1 places', (i, (v, s, _)) <- P.zip [0 ..] four]
      , ready = (chance 64, chance 4096, chance 262144), dice = dice'
      , refused = (if okR then Nothing else ar, if okA then Nothing else aw, if okW then Nothing else w) }
 where
  (r, a, d) = refused
  (okR, okA, okW) = ready
  ar = if arvalid m then Just (araddr m, arlen m) else Nothing
  aw = if awvalid m then Just (awaddr m) else Nothing
  w = if wvalid m then Just (wdata m, wstrb m, wlast m) else Nothing
  crosses x n = toInteger x `mod` 4096 + 16 * (toInteger n + 1) > 4096 || toInteger x `mod` 16 /= 0
  dice' = (dice * 1103515245 + 12345) `mod` 2147483648
  chance salt = not pauses || (dice' `div` salt) `mod` 4 /= 0
  extra = if pauses then (dice' `div` 16) `mod` 60 else 0
  (shown', reading') = case [(P.max 0 (n - 1), x, k) | (n, x, k) <- reading] of
    ((0, x, k) : rest) | chance 1024 -> (Just (contentOf x, k == 1), [(0, x + 16, k - 1) | k > 1] P.++ rest)
    rest -> (Nothing, rest)
  places' = places P.++ [toInteger x | okA, Just x <- [aw]]
  parts' = parts P.++ [x | okW, Just x <- [w]]
  four = P.take 4 parts'
  written = if not (P.null places') && P.length four == 4 then 1 else 0
  waiting = P.map (P.max 0 . subtract 1) (if P.take 1 answers == [0] then P.drop 1 answers else answers)

portOutput :: Port -> MasterIn
portOutput Port{..} = MasterIn
  { arready = a, awready = b, wready = c, rvalid = isJust shown, rdata = maybe 0 P.fst shown, rlast = maybe False P.snd shown
  , rresp = 0, bresp = 0, bvalid = P.take 1 answers == [0] }
 where (a, b, c) = ready

memory4 :: HiddenClockResetEnable dom => Int -> Bool -> Vec 4 (Signal dom MasterOut) -> Vec 4 (Signal dom Port)
memory4 latency pauses = zipWith port (1 :> 22 :> 333 :> 4444 :> Nil)
 where port seed m = p where p = register (Port [] Nothing [] [] [] [] (False, False, False) (Nothing, Nothing, Nothing) seed) (nextPort latency pauses <$> p <*> m)

-- | Where a beat of the chip is, in beats of DRAM.
placeOf :: Windows -> Integer -> Integer
placeOf (Windows lower upper border) a
  | a < toInteger border = toInteger upper * 64 + a
  | otherwise            = toInteger lower * 64 + a - toInteger border

beatAt :: Windows -> Integer -> Beat
beatAt w a = pack (reverse (map (\i -> contentOf (placeOf w a * 64 + 16 * i)) (0 :> 1 :> 2 :> 3 :> Nil)))

-- | Anywhere, so that many cross the end of a page.
randomBurst :: Gen Burst
randomBurst = do
  n <- P.max 1 . P.min 64 <$> choose (-20, 90 :: Int)
  a <- choose (0, 2 P.^ (26 :: Int) - 65 :: Int)
  pure (Burst (P.fromIntegral a) (P.fromIntegral n))

expected :: Windows -> [Burst] -> [Beat]
expected w bursts = [beatAt w (toInteger a + i) | Burst a n <- bursts, i <- [0 .. toInteger n - 1]]

-- | Beats in the order in which they arrive, and the cycles this took.
beatsRead :: Int -> Bool -> Windows -> [Burst] -> ([Beat], Int)
beatsRead latency pauses windows bursts = (catMaybes outs, P.length outs)
 where
  total = P.sum (P.map (P.fromIntegral . count) bursts) :: Int
  outs = untilAll total (P.take (200 * total + 5000) (sample (withClockResetEnable @System clockGen resetGen enableGen simulation)))
  untilAll 0 _ = []
  untilAll _ [] = error "the data never came"
  untilAll n (x : xs) = x : untilAll (if isJust x then n - 1 else n) xs
  simulation :: HiddenClockResetEnable System => Signal System (Maybe Beat)
  simulation = (\t b -> if t then b else Nothing) <$> beatTaken <*> incoming mem
   where
    list = register bursts ((\ok l -> if ok then P.drop 1 l else l) <$> burstAccepted mem <*> list)
    offered = (\case { (b : _) -> Just b; _ -> Nothing }) <$> list
    noise = register (99 :: Unsigned 31) ((\x -> x * 1103515245 + 12345) <$> noise)
    beatTaken = (\b x -> isJust b && (not pauses || slice d12 d10 x /= 0)) <$> incoming mem <*> noise
    (mem, outs', _) = memoryPorts (pure windows) (Requests offered beatTaken (pure Nothing)) (map (fmap portOutput) ports)
    ports = memory4 latency pauses outs'

spec :: Spec
spec = describe "Memory ports" $ do
  it "deliver random bursts in order, cut at pages and at the end of the upper window, with random delays and pauses" $ do
    bursts <- generate (vectorOf 400 randomBurst)
    lower <- generate (choose (0, 2 P.^ (27 :: Int) - 1 :: Int))
    upper <- generate (choose (0, 2 P.^ (27 :: Int) - 1 :: Int))
    border <- generate (choose (0, 2 P.^ (26 :: Int) - 1 :: Int))
    let w = Windows (P.fromIntegral lower) (P.fromIntegral upper) (P.fromIntegral border)
        -- And bursts that cross the border, or start right at it.
        across = [Burst (P.fromIntegral (P.max 0 (border - k))) 64 | k <- [1, 17, 63, 0]]
        bursts' = bursts P.++ across
    (P.fst (beatsRead 30 True w bursts') == expected w bursts') `shouldBe` True

  it "a burst that crosses the end of the upper window goes on at the start of the lower one" $ do
    let w = Windows 0x58000 0x800000 1000
        bursts = [Burst 990 30, Burst 1000 64, Burst 1030 40, Burst 0 64, Burst 999 1]
    (P.fst (beatsRead 30 True w bursts) == expected w bursts) `shouldBe` True

  it "read long stretches at nearly one beat per cycle, at a latency of 100 cycles" $ do
    let (found, cycles) = beatsRead 100 False (Windows 0x800000 0 0) [Burst (64 * i) 64 | i <- [0 .. 99]]
    P.putStrLn ("      6400 beats in " P.++ show cycles P.++ " cycles")
    P.length found `shouldBe` 6400
    cycles `shouldSatisfy` (< 6650)

  it "write each byte once, to the lower window, and report when everything is visible" $ do
    addresses <- generate (vectorOf 60 (choose (1000, 2 P.^ (26 :: Int) - 1 :: Int)))
    writes <- P.zipWith (\p (mask, v) -> Write (P.fromIntegral p) mask v) addresses
                <$> generate (vectorOf 60 ((,) <$> arbitraryBoundedIntegral <*> arbitraryBoundedIntegral))
    let w = Windows 0x812345 0x800000 1000
        (port, answered) = P.last (sampleN 12000 (withClockResetEnable @System clockGen resetGen enableGen simulation))
        simulation :: HiddenClockResetEnable System => Signal System (Port, (Bool, Int))
        simulation = bundle (head ports, bundle ((&&) <$> written mem <*> (P.null <$> list), wrong))
         where
          list = register writes ((\ok l -> if ok then P.drop 1 l else l) <$> writeAccepted mem <*> list)
          offered = (\case { (b : _) -> Just b; _ -> Nothing }) <$> list
          -- "written" may never be shown while the memory still has something to do.
          wrong = register 0 ((\x p n -> if x && not (P.null (answers p) && P.null (places p) && P.null (parts p)) then n + 1 else n) <$> written mem <*> head ports <*> wrong)
          (mem, outs', _) = memoryPorts (pure w) (Requests (pure Nothing) (pure False) offered) (map (fmap portOutput) ports)
          ports = memory4 30 True outs'
        stores = [ (placeOf w (toInteger p) * 64 + 16 * i, P.fromInteger (toInteger v `div` 2 P.^ (128 * i)), P.fromInteger (toInteger mask `div` 2 P.^ (16 * i)))
                 | Write p mask v <- writes, i <- [0 .. 3] ]
    answered `shouldBe` (True, 0)
    (stored port == stores) `shouldBe` True
