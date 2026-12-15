// SPDX-License-Identifier: Apache-2.0
// Caravel-compatible top-level user project wrapper.
// The port list follows the Efabless Caravel user_project_wrapper template.
`include "defines.v"
`default_nettype none
module user_project_wrapper #(
    parameter BITS = 32
) (
`ifdef USE_POWER_PINS
    inout vdda1,
    inout vdda2,
    inout vssa1,
    inout vssa2,
    inout vccd1,
    inout vccd2,
    inout vssd1,
    inout vssd2,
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
    input  [127:0] la_data_in,
    output [127:0] la_data_out,
    input  [127:0] la_oenb,
    input  [`MPRJ_IO_PADS-1:0] io_in,
    output [`MPRJ_IO_PADS-1:0] io_out,
    output [`MPRJ_IO_PADS-1:0] io_oeb,
    inout [`MPRJ_IO_PADS-10:0] analog_io,
    input user_clock2,
    output [2:0] user_irq
);
    // Caravel supplies the actual GPIO pads, ESD structures, supply pads and pad ring.
    assign analog_io = {(`MPRJ_IO_PADS-9){1'bz}};

    // GPIO[8:29] are unused and remain management-controlled high-impedance inputs.
    assign io_out[29:8] = 22'b0;
    assign io_oeb[29:8] = 22'h3fffff;

    n2s_caravel_user_project #(.BITS(16)) mprj (
`ifdef USE_POWER_PINS
        .vccd1(vccd1),
        .vssd1(vssd1),
`endif
        .wb_clk_i(wb_clk_i),
        .wb_rst_i(wb_rst_i),
        .wbs_stb_i(wbs_stb_i),
        .wbs_cyc_i(wbs_cyc_i),
        .wbs_we_i(wbs_we_i),
        .wbs_sel_i(wbs_sel_i),
        .wbs_dat_i(wbs_dat_i),
        .wbs_adr_i(wbs_adr_i),
        .wbs_ack_o(wbs_ack_o),
        .wbs_dat_o(wbs_dat_o),
        .la_data_in(la_data_in),
        .la_data_out(la_data_out),
        .la_oenb(la_oenb),
        .io_in({io_in[37:30], io_in[7:0]}),
        .io_out({io_out[37:30], io_out[7:0]}),
        .io_oeb({io_oeb[37:30], io_oeb[7:0]}),
        .irq(user_irq)
    );

    // V1 uses wb_clk_i; the independent clock is reserved.
    wire unused_user_clock2 = user_clock2;
endmodule
`default_nettype wire
