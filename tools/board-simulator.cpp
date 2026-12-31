// The board in simulation: the design "board" (OpenVLM.Board), or "memory_test" (OpenVLM.Board.MemoryTest), with its four memory ports, simulated with Verilator. A program
// drives it through the registers, as on the real board, with one command per line on standard input (host/chip.py):
//
//   put <address> <value>          write a register                                    -> ok
//   get <address>                  read a register                                     -> value <number>
//   wait                           until "finished" is set                             -> finished <cycles waited>
//   load <address> <file> [<from> <bytes>]
//                                  copy a file, or so many of its bytes from <from> on, into the memory from <address> on -> ok
//   save <address> <bytes> <file>  copy so many bytes of the memory into a file        -> ok
//
// Register addresses are bytes; memory addresses are physical, in bytes, and a file may not leave its window. All numbers are
// decimal. After an error it answers "error <reason>" and stops. See host/chip.py.
//
//   Vdesign <bytes> <physical address> [<bytes> <physical address>] [random [<seed>]]
//
// The memory is one window, or two, as the board's two windows of 2 GB (at 0 and at 0x8_0000_0000).
// Each memory port delivers 16 bytes per cycle, 100 cycles after a request; a write reaches the memory when it is answered, 100
// cycles after it is complete. With "random", the ports also pause and answer later at random, from <seed> (12345 if none). Only port 0 may write, as the
// memory ports send all writes through it.
#include <sys/mman.h>
#include <cstdio>
#include <cstring>
#include <deque>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include "Vdesign.h"
#include "verilated.h"

static const uint64_t LATENCY = 100;
static const uint64_t PATIENCE = 4000000000ULL;  // a whole picture in the encoder is about 1,019 million cycles

static uint32_t dice = 12345;
static bool pauses = false;
static bool go(int one_in) { dice = dice * 1664525 + 1013904223; return !pauses || (dice >> 16) % one_in != 0; }

int main(int argc, char** argv) {
  struct Window { uint64_t base, size; uint8_t* bytes; };
  std::vector<Window> windows;
  int a = 1;
  for (; a + 1 < argc && windows.size() < 2 && std::string(argv[a]) != "random"; a += 2) {
    Window w{std::stoull(argv[a + 1]), std::stoull(argv[a]), nullptr};
    w.bytes = static_cast<uint8_t*>(mmap(nullptr, w.size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
    if (w.bytes == MAP_FAILED) { std::cerr << "not enough memory\n"; return 2; }
    windows.push_back(w);
  }
  if (windows.empty()) { std::cerr << "usage: Vdesign <bytes> <physical address> [<bytes> <physical address>] [random [<seed>]]\n"; return 2; }
  pauses = a < argc && std::string(argv[a]) == "random";
  if (pauses && a + 1 < argc) dice = static_cast<uint32_t>(std::stoul(argv[a + 1]));
  // The bytes at a physical address, if all `bytes` of them are in one window.
  auto where = [&](uint64_t at, uint64_t bytes) -> uint8_t* {
    for (const Window& w : windows)
      if (at >= w.base && at + bytes <= w.base + w.size) return w.bytes + (at - w.base);
    return nullptr;
  };

  VerilatedContext context;
  Vdesign top(&context);
  uint64_t cycle = 0;
  std::string error;

  struct Read { uint64_t at; int left; uint64_t ready; };
  std::deque<Read> reads[4];
  struct Part { uint32_t data[4]; uint32_t strobe; };
  std::deque<Part> parts;
  uint64_t write_at = 0;
  bool have_address = false;
  struct Pending { uint64_t at; Part part[4]; uint64_t ready; };
  std::deque<Pending> writes;
  auto check = [&](uint64_t at, uint64_t length, int width, int kind) {
    if (at % 16 || width != 4 || kind != 1 || at % 4096 + 16 * length > 4096) error = "wrong burst";
    else if (!where(at, 16 * length)) error = "address outside the memory";
  };

  // One clock cycle. Outputs are read just before the rising edge, inputs change just after it.
  auto tick = [&] {
    top.clk = 0; top.eval();
#define REQUEST(n) if (top.m##n##_axi_arvalid && top.m##n##_axi_arready) { \
      check(top.m##n##_axi_araddr, top.m##n##_axi_arlen + 1, top.m##n##_axi_arsize, top.m##n##_axi_arburst); \
      reads[n].push_back({uint64_t(top.m##n##_axi_araddr), int(top.m##n##_axi_arlen) + 1, cycle + LATENCY + (go(8) ? 0 : 200)}); } \
    if (!top.m##n##_axi_rready) error = "a port has to wait";
    REQUEST(0) REQUEST(1) REQUEST(2) REQUEST(3)
    if (top.m1_axi_awvalid || top.m2_axi_awvalid || top.m3_axi_awvalid) error = "a write on a port other than 0";
    if (top.m0_axi_awvalid && top.m0_axi_awready) {
      check(top.m0_axi_awaddr, top.m0_axi_awlen + 1, top.m0_axi_awsize, top.m0_axi_awburst);
      if (have_address || top.m0_axi_awlen != 3) error = "unexpected write";
      write_at = top.m0_axi_awaddr;
      have_address = true;
    }
    if (top.m0_axi_wvalid && top.m0_axi_wready) {
      Part p;
      for (int i = 0; i < 4; i++) p.data[i] = top.m0_axi_wdata[i];
      p.strobe = top.m0_axi_wstrb;
      parts.push_back(p);
      if (top.m0_axi_wlast != (parts.size() == 4)) error = "wrong end of a write";
    }
    const bool answered = top.m0_axi_bvalid && top.m0_axi_bready;
    if (!error.empty()) return;

    top.clk = 1; top.eval();
    if (have_address && parts.size() == 4) {
      Pending w;
      w.at = write_at;
      for (int i = 0; i < 4; i++) w.part[i] = parts[i];
      w.ready = cycle + (pauses ? 400 : LATENCY);
      writes.push_back(w);
      parts.clear();
      have_address = false;
    }
    if (answered) top.m0_axi_bvalid = 0;
    if (!top.m0_axi_bvalid && !writes.empty() && writes.front().ready <= cycle) {
      const Pending& w = writes.front();
      uint8_t* memory = where(w.at, 64);
      for (int i = 0; i < 4; i++)
        for (int b = 0; b < 16; b++)
          if (w.part[i].strobe >> b & 1) memory[16 * i + b] = reinterpret_cast<const uint8_t*>(w.part[i].data)[b];
      writes.pop_front();
      top.m0_axi_bvalid = 1;
    }
#define DELIVER(n) top.m##n##_axi_arready = go(4); top.m##n##_axi_rvalid = 0; \
    if (!reads[n].empty() && reads[n].front().ready <= cycle && go(16)) { \
      Read& r = reads[n].front(); \
      std::memcpy(&top.m##n##_axi_rdata[0], where(r.at, 16), 16); r.at += 16; \
      top.m##n##_axi_rlast = r.left == 1; top.m##n##_axi_rvalid = 1; \
      if (--r.left == 0) reads[n].pop_front(); }
    DELIVER(0) DELIVER(1) DELIVER(2) DELIVER(3)
    top.m0_axi_awready = go(4);
    top.m0_axi_wready = go(4);
    top.m0_axi_bresp = 0;
    top.m0_axi_rresp = top.m1_axi_rresp = top.m2_axi_rresp = top.m3_axi_rresp = 0;
    top.eval();
    cycle++;
  };

  auto put = [&](uint32_t at, uint32_t value) {
    top.s_axi_awaddr = at; top.s_axi_wdata = value; top.s_axi_wstrb = 15; top.s_axi_awvalid = top.s_axi_wvalid = 1; top.s_axi_bready = 1;
    for (int i = 0; i < 100; i++) {
      top.clk = 0; top.eval();
      const bool accepted = top.s_axi_awready && top.s_axi_wready, done = top.s_axi_bvalid;
      tick();
      if (accepted) top.s_axi_awvalid = top.s_axi_wvalid = 0;
      if (done) return;
    }
    error = "no answer to a register write";
  };
  auto get = [&](uint32_t at) -> uint32_t {
    top.s_axi_araddr = at; top.s_axi_arvalid = 1; top.s_axi_rready = 1;
    for (int i = 0; i < 100; i++) {
      top.clk = 0; top.eval();
      const bool accepted = top.s_axi_arready, done = top.s_axi_rvalid;
      const uint32_t value = top.s_axi_rdata;
      tick();
      if (accepted) top.s_axi_arvalid = 0;
      if (done) return value;
    }
    error = "no answer to a register read";
    return 0;
  };

  top.rst = 1;
  for (int i = 0; i < 5; i++) tick();
  top.rst = 0;

  std::string line;
  while (error.empty() && std::getline(std::cin, line)) {
    std::istringstream in(line);
    std::string command, answer = "ok", path;
    uint64_t at = 0, count = 0;
    uint32_t value = 0;
    in >> command;
    if (command == "put" && in >> at >> value) put(at, value);
    else if (command == "get" && in >> at) answer = "value " + std::to_string(get(at));
    else if (command == "wait") {
      const uint64_t first = cycle;
      while (!top.finished && error.empty()) {
        tick();
        if (cycle - first > PATIENCE) error = "the hardware does not finish";
      }
      answer = "finished " + std::to_string(cycle - first);
    } else if (command == "load" && in >> at >> path) {
      uint64_t from = 0, bytes = 0;
      const bool part = bool(in >> from >> bytes);
      FILE* f = fopen(path.c_str(), "rb");
      if (!f) error = "cannot read " + path;
      else {
        fseek(f, 0, SEEK_END);
        if (!part) bytes = ftell(f);
        fseek(f, from, SEEK_SET);
        uint8_t* memory = where(at, bytes);
        if (!memory) error = "the file does not fit into a window of the memory";
        else if (fread(memory, 1, bytes, f) != bytes) error = "cannot read all of " + path;
        fclose(f);
      }
    } else if (command == "save" && in >> at >> count >> path) {
      const uint8_t* memory = where(at, count);
      FILE* f = memory ? fopen(path.c_str(), "wb") : nullptr;
      if (!f) error = "cannot write " + path;
      else {
        if (fwrite(memory, 1, count, f) != count) error = "cannot write all of " + path;
        fclose(f);
      }
    } else error = "unknown command: " + line;
    if (error.empty()) std::cout << answer << std::endl;
  }
  top.final();
  if (!error.empty()) { std::cout << "error " << error << " at cycle " << cycle << std::endl; return 1; }
}
