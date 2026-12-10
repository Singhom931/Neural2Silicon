// SPDX-License-Identifier: Apache-2.0
// Wishbone-controlled digital N2S macro with an 8-vector functional BIST.
// 0x00 CONTROL: write bit 0=start inference, bit 1=clear done/overrun.
// 0x04 INPUT: four packed signed INT8 values.
// 0x08 OUTPUT: two packed signed INT8 values (read-only).
// 0x0c STATUS: bit0=done, bit1=busy, bit2=overrun.
// 0x10 ID: ASCII "N2S1".
// 0x14 BIST_CONTROL: write bit 0=start BIST, bit 1=clear BIST result.
// 0x18 BIST_STATUS: bit0=done, bit1=active, bit2=pass, bit3=fail,
//                   bits[6:4]=last/completed vector index.
\`default_nettype none
module n2s_caravel_user_project #(
    parameter BITS = 16
) (
\`ifdef USE_POWER_PINS
    inout vccd1,
    inout vssd1,
\`endif
    input wb_clk_i,
    input wb_rst_i,
    input wbs_stb_i,
    input wbs_cyc_i,
    input wbs_we_i,
    input [3:0] wbs_sel_i,
    input [31:0] wbs_dat_i,
    input [31:0] wbs_adr_i,
    output wire wbs_ack_o,
    output wire [31:0] wbs_dat_o,
    input  [127:0] la_data_in,
    output wire [127:0] la_data_out,
    input  [127:0] la_oenb,
    input  [BITS-1:0] io_in,
    output reg [BITS-1:0] io_out,
    output reg [BITS-1:0] io_oeb,
    output wire [2:0] irq
);
    reg wb_ack;
    reg [31:0] input_data;
    reg [31:0] core_input;
    reg [15:0] result_data;
    reg core_in_valid;
    reg busy;
    reg done;
    reg overrun;
    reg bist_active;
    reg bist_done;
    reg bist_pass;
    reg bist_fail;
    reg [2:0] bist_index;

    wire core_out_valid;
    wire signed [15:0] core_output;
    assign wbs_ack_o = wb_ack;

    n2s_sky130_top u_n2s_accelerator (
        .clk(wb_clk_i),
        .rst_n(~wb_rst_i),
        .in_valid(core_in_valid),
        .in_data(core_input),
        .out_valid(core_out_valid),
        .out_data(core_output)
    );

    function [31:0] bist_input_vector;
        input [2:0] index;
        begin
            case (index)
                3'd0: bist_input_vector = 32'h00000000;
                3'd1: bist_input_vector = 32'h04030201;
                3'd2: bist_input_vector = 32'hfcfdfeff;
                3'd3: bist_input_vector = 32'h7f7f7f7f;
                3'd4: bist_input_vector = 32'h81818181;
                3'd5: bist_input_vector = 32'hb03cd814;
                3'd6: bist_input_vector = 32'h007f0081;
                default: bist_input_vector = 32'h01817f00;
            endcase
        end
    endfunction

    function [15:0] bist_expected_output;
        input [2:0] index;
        begin
            case (index)
                3'd0: bist_expected_output = 16'h02ff;
                3'd1: bist_expected_output = 16'h02ff;
                3'd2: bist_expected_output = 16'h02ff;
                3'd3: bist_expected_output = 16'h02ff;
                3'd4: bist_expected_output = 16'hfec8;
                3'd5: bist_expected_output = 16'h03f1;
                3'd6: bist_expected_output = 16'hb2d5;
                default: bist_expected_output = 16'h04e1;
            endcase
        end
    endfunction

    reg [31:0] read_data;
    always @* begin
        case (wbs_adr_i[7:2])
            6'h00: read_data = {29'b0, overrun, busy, done};
            6'h01: read_data = input_data;
            6'h02: read_data = {16'b0, result_data};
            6'h03: read_data = {29'b0, overrun, busy, done};
            6'h04: read_data = 32'h4e32_5331; // "N2S1"
            6'h06: read_data = {25'b0, bist_index, bist_fail, bist_pass, bist_active, bist_done};
            default: read_data = 32'h0000_0000;
        endcase
    end
    assign wbs_dat_o = read_data;

    // GPIO[5]=busy, GPIO[6]=done, GPIO[7]=ready. Others are high impedance.
    always @* begin
        io_out = {BITS{1'b0}};
        io_oeb = {BITS{1'b1}};
        if (BITS > 7) begin
            io_out[5] = busy;
            io_out[6] = done;
            io_out[7] = ~busy;
            io_oeb[5] = 1'b0;
            io_oeb[6] = 1'b0;
            io_oeb[7] = 1'b0;
        end
    end

    assign la_data_out = {
        70'b0, bist_index, bist_fail, bist_pass, bist_done, bist_active,
        overrun, done, busy, result_data, input_data
    };
    // IRQ[0]=inference done, IRQ[1]=overrun, IRQ[2]=BIST complete.
    assign irq = {bist_done, overrun, done};

    always @(posedge wb_clk_i) begin
        if (wb_rst_i) begin
            wb_ack <= 1'b0;
            input_data <= 32'b0;
            core_input <= 32'b0;
            result_data <= 16'b0;
            core_in_valid <= 1'b0;
            busy <= 1'b0;
            done <= 1'b0;
            overrun <= 1'b0;
            bist_active <= 1'b0;
            bist_done <= 1'b0;
            bist_pass <= 1'b0;
            bist_fail <= 1'b0;
            bist_index <= 3'b0;
        end else begin
            wb_ack <= 1'b0;
            core_in_valid <= 1'b0;

            if (wbs_cyc_i && wbs_stb_i && !wb_ack) begin
                wb_ack <= 1'b1;
                if (wbs_we_i) begin
                    case (wbs_adr_i[7:2])
                        6'h00: begin
                            if (wbs_sel_i[0]) begin
                                if (wbs_dat_i[1]) begin
                                    done <= 1'b0;
                                    overrun <= 1'b0;
                                end
                                if (wbs_dat_i[0]) begin
                                    if (!busy && !bist_active) begin
                                        core_input <= input_data;
                                        core_in_valid <= 1'b1;
                                        busy <= 1'b1;
                                        done <= 1'b0;
                                    end else begin
                                        overrun <= 1'b1;
                                    end
                                end
                            end
                        end
                        6'h01: begin
                            if (wbs_sel_i[0]) input_data[7:0]   <= wbs_dat_i[7:0];
                            if (wbs_sel_i[1]) input_data[15:8]  <= wbs_dat_i[15:8];
                            if (wbs_sel_i[2]) input_data[23:16] <= wbs_dat_i[23:16];
                            if (wbs_sel_i[3]) input_data[31:24] <= wbs_dat_i[31:24];
                        end
                        6'h05: begin
                            if (wbs_sel_i[0]) begin
                                if (wbs_dat_i[1] && !bist_active) begin
                                    bist_done <= 1'b0;
                                    bist_pass <= 1'b0;
                                    bist_fail <= 1'b0;
                                    bist_index <= 3'b0;
                                end
                                if (wbs_dat_i[0]) begin
                                    if (!busy && !bist_active) begin
                                        bist_active <= 1'b1;
                                        bist_done <= 1'b0;
                                        bist_pass <= 1'b0;
                                        bist_fail <= 1'b0;
                                        bist_index <= 3'b0;
                                        done <= 1'b0;
                                        overrun <= 1'b0;
                                    end else begin
                                        overrun <= 1'b1;
                                    end
                                end
                            end
                        end
                        default: begin
                            // Output, status, ID and BIST status registers are read-only.
                        end
                    endcase
                end
            end

            // Run the deterministic vector suite through the same inference core.
            if (bist_active && !busy && !core_in_valid) begin
                core_input <= bist_input_vector(bist_index);
                core_in_valid <= 1'b1;
                busy <= 1'b1;
            end

            if (core_out_valid) begin
                result_data <= core_output;
                busy <= 1'b0;
                if (bist_active) begin
                    if (core_output != bist_expected_output(bist_index))
                        bist_fail <= 1'b1;
                    if (bist_index == 3'd7) begin
                        bist_active <= 1'b0;
                        bist_done <= 1'b1;
                        done <= 1'b1;
                        if (!bist_fail && (core_output == bist_expected_output(bist_index)))
                            bist_pass <= 1'b1;
                        else
                            bist_fail <= 1'b1;
                    end else begin
                        bist_index <= bist_index + 1'b1;
                    end
                end else begin
                    done <= 1'b1;
                end
            end
        end
    end

    // LA input and unused GPIO input pins are intentionally reserved in V1.
    wire unused_inputs = ^io_in ^ ^la_data_in ^ ^la_oenb;
endmodule
\`default_nettype wire
