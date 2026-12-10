// SPDX-License-Identifier: Apache-2.0
// Black-box declaration used while hardening the Caravel wrapper.
// Replace with the actual gate-level macro netlist produced by OpenLane.
`default_nettype none
module n2s_caravel_user_project (
`ifdef USE_POWER_PINS
    inout vccd1,
    inout vssd1,
`endif
    input wb_clk_i,
    input wb_rst_i,
    input wbs_stb_i,
    input wbs_cyc_i,
    input wbs_we_i,
    input [3:0] wbs_sel_i,
    input [31:0] wbs_dat_i,
    input [31:0] wbs_adr_i,
    output wbs_ack_o,
    output [31:0] wbs_dat_o,
    input [127:0] la_data_in,
    output [127:0] la_data_out,
    input [127:0] la_oenb,
    input [15:0] io_in,
    output [15:0] io_out,
    output [15:0] io_oeb,
    output [2:0] irq
);
endmodule
`default_nettype wire
