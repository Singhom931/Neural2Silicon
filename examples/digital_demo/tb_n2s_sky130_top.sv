// Self-checking regression for the deterministic compact 4-4-2 N2S fixture.
// Packing: feature 0 is the least-significant byte of in_data/out_data.
\`timescale 1ns/1ps
module tb_n2s_sky130_top;
    logic clk = 1'b0;
    logic rst_n = 1'b0;
    logic in_valid = 1'b0;
    logic signed [31:0] in_data = '0;
    wire out_valid;
    wire signed [15:0] out_data;
    integer checked = 0;

    n2s_sky130_top dut (
        .clk(clk), .rst_n(rst_n), .in_valid(in_valid),
        .in_data(in_data), .out_valid(out_valid), .out_data(out_data)
    );

    always #5 clk = ~clk;

    task automatic send_and_check(input logic [31:0] sample, input logic [15:0] expected);
        begin
            @(negedge clk);
            in_data = sample;
            in_valid = 1'b1;
            @(negedge clk);
            in_valid = 1'b0;
            wait (out_valid === 1'b1);
            #1;
            if (out_data !== expected) begin
                $display("FAIL sample=%08h expected=%04h observed=%04h", sample, expected, out_data);
                $fatal(1, "digital demo circuit output mismatch");
            end
            checked = checked + 1;
            $display("PASS sample=%08h output=%04h", sample, out_data);
            @(negedge clk);
        end
    endtask

    initial begin
        #12;
        rst_n = 1'b1;
        send_and_check(32'h00000000, 16'h02ff);
        send_and_check(32'h04030201, 16'h02ff);
        send_and_check(32'hfcfdfeff, 16'h02ff);
        send_and_check(32'h7f7f7f7f, 16'h02ff);
        send_and_check(32'h81818181, 16'hfec8);
        send_and_check(32'hb03cd814, 16'h03f1);
        send_and_check(32'h007f0081, 16'hb2d5);
        send_and_check(32'h01817f00, 16'h04e1);
        $display("PASS: %0d fixed-point reference vectors", checked);
        $finish;
    end
endmodule
