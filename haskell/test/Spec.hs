module Spec (main) where

import Clash.Prelude

import Test.Hspec
import qualified OpenVLM.AttentionSpec (spec)
import qualified OpenVLM.BoardSpec (spec)
import qualified OpenVLM.CandidatesSpec (spec)
import qualified OpenVLM.ConverterSpec (spec)
import qualified OpenVLM.VisionSpec (spec)
import qualified OpenVLM.LanguageLayersSpec (spec)
import qualified OpenVLM.LanguageSpec (spec)
import qualified OpenVLM.LayersSpec (spec)
import qualified OpenVLM.EngineSpec (spec)
import qualified OpenVLM.ExponentialSpec (spec)
import qualified OpenVLM.MemoryPortsSpec (spec)
import qualified OpenVLM.MemoryTestSpec (spec)
import qualified OpenVLM.StateSpec (spec)
import qualified OpenVLM.VectorUnitSpec (spec)

main :: IO ()
main = hspec (OpenVLM.StateSpec.spec >> OpenVLM.VisionSpec.spec >> OpenVLM.EngineSpec.spec >> OpenVLM.AttentionSpec.spec >> OpenVLM.ConverterSpec.spec >> OpenVLM.LanguageSpec.spec >> OpenVLM.LayersSpec.spec >> OpenVLM.LanguageLayersSpec.spec >> OpenVLM.BoardSpec.spec
  >> OpenVLM.MemoryPortsSpec.spec >> OpenVLM.MemoryTestSpec.spec >> OpenVLM.CandidatesSpec.spec >> OpenVLM.ExponentialSpec.spec >> OpenVLM.VectorUnitSpec.spec)
