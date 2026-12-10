// Wishbone-level self-checking regression for the Caravel adapter and BIST.
\`include "defines.v"
module tb_n2s_caravel_wishbone;
    reg wb_clk_i = 1'b0;
    reg wb_rst_i = 1'b1;
    reg wbs_stb_i = 1'b0;
    reg wbs_cyc_i = 1'b0;
    reg wbs_we_i = 1'b0;
    reg [3:0] wbs_sel_i = 4'b0;
    reg [31:0] wbs_dat_i = 32'b0;
    reg [31:0] wbs_adr_i = 32'b0;
    wire wbs_ack_o;
    wire [31:0] wbs_dat_o;
    reg [127:0] la_data_in = 128'b0;
    wire [127:0] la_data_out;
    reg [127:0] la_oenb = {128{1'b1}};
    reg [\`MPRJ_IO_PADS-1:0] io_in = {\`MPRJ_IO_PADS{1'b0}};
    wire [\`MPRJ_IO_PADS-1:0] io_out;
    wire [\`MPRJ_IO_PADS-1:0] io_oeb;
    tri [\`MPRJ_IO_PADS-10:0] analog_io;
    reg user_clock2 = 1'b0;
    wire [2:0] user_irq;
    integer i;
    integer poll;
    reg [31:0] status;
    reg [31:0] observed;
    reg [31:0] samples [0:7];
    reg [15:0] expected [0:7];

    always #5 wb_clk_i = ~wb_clk_i;

    user_project_wrapper dut (
        .wb_clk_i(wb_clk_i), .wb_rst_i(wb_rst_i),
        .wbs_stb_i(wbs_stb_i), .wbs_cyc_i(wbs_cyc_i), .wbs_we_i(wbs_we_i),
        .wbs_sel_i(wbs_sel_i), .wbs_dat_i(wbs_dat_i), .wbs_adr_i(wbs_adr_i),
        .wbs_ack_o(wbs_ack_o), .wbs_dat_o(wbs_dat_o),
        .la_data_in(la_data_in), .la_data_out(la_data_out), .la_oenb(la_oenb),
        .io_in(io_in), .io_out(io_out), .io_oeb(io_oeb), .analog_io(analog_io),
        .user_clock2(user_clock2), .user_irq(user_irq)
    );

    task automatic wb_write(input [31:0] address, input [31:0] data);
        begin
            @(negedge wb_clk_i);
            wbs_adr_i = address; wbs_dat_i = data; wbs_sel_i = 4'b1111;
            wbs_we_i = 1'b1; wbs_cyc_i = 1'b1; wbs_stb_i = 1'b1;
            @(posedge wb_clk_i);
            while (wbs_ack_o !== 1'b1) @(posedge wb_clk_i);
            @(negedge wb_clk_i);
            wbs_stb_i = 1'b0; wbs_cyc_i = 1'b0; wbs_we_i = 1'b0; wbs_sel_i = 4'b0;
            @(negedge wb_clk_i);
        end
    endtask

    task automatic wb_read(input [31:0] address, output [31:0] data);
        begin
            @(negedge wb_clk_i);
            wbs_adr_i = address; wbs_dat_i = 32'b0; wbs_sel_i = 4'b0;
            wbs_we_i = 1'b0; wbs_cyc_i = 1'b1; wbs_stb_i = 1'b1;
            @(posedge wb_clk_i);
            while (wbs_ack_o !== 1'b1) @(posedge wb_clk_i);
            data = wbs_dat_o;
            @(negedge wb_clk_i);
            wbs_stb_i = 1'b0; wbs_cyc_i = 1'b0;
            @(negedge wb_clk_i);
        end
    endtask

    initial begin
        samples[0] = 32'h00000000; expected[0] = 16'h02ff;
        samples[1] = 32'h04030201; expected[1] = 16'h02ff;
        samples[2] = 32'hfcfdfeff; expected[2] = 16'h02ff;
        samples[3] = 32'h7f7f7f7f; expected[3] = 16'h02ff;
        samples[4] = 32'h81818181; expected[4] = 16'hfec8;
        samples[5] = 32'hb03cd814; expected[5] = 16'h03f1;
        samples[6] = 32'h007f0081; expected[6] = 16'hb2d5;
        samples[7] = 32'h01817f00; expected[7] = 16'h04e1;

        repeat (4) @(posedge wb_clk_i);
        @(negedge wb_clk_i); wb_rst_i = 1'b0;
        repeat (2) @(posedge wb_clk_i);

        wb_read(32'h00000010, observed);
        if (observed !== 32'h4e325331) $fatal(1, "N2S Caravel ID mismatch: %08h", observed);

        for (i = 0; i < 8; i = i + 1) begin
            wb_write(32'h00000004, samples[i]);
            wb_write(32'h00000000, 32'h00000001);
            status = 32'b0;
            for (poll = 0; poll < 12; poll = poll + 1) begin
                wb_read(32'h0000000c, status);
                if (status[0]) poll = 12;
            end
            if (!status[0] || status[1])
                $fatal(1, "N2S completion timeout/status for sample %0d: %08h", i, status);
            wb_read(32'h00000008, observed);
            if (observed[15:0] !== expected[i])
                $fatal(1, "Wishbone mismatch sample %0d: expected %04h, got %04h",
                       i, expected[i], observed[15:0]);
            if (io_oeb[5] !== 1'b0 || io_oeb[6] !== 1'b0 || io_oeb[7] !== 1'b0)
                $fatal(1, "N2S status GPIOs are not enabled as outputs");
            if (io_out[5] !== 1'b0 || io_out[6] !== 1'b1 || io_out[7] !== 1'b1)
                $fatal(1, "N2S status GPIOs do not reflect completed inference");
            if (user_irq[0] !== 1'b1) $fatal(1, "N2S done interrupt did not assert");
            $display("PASS Wishbone sample=%08h output=%04h", samples[i], observed[15:0]);
            wb_write(32'h00000000, 32'h00000002);
        end
        $display("PASS: 8 Caravel Wishbone inference transactions");

        // Start BIST; allow up to 80 Wishbone polls for all eight datapath vectors.
        wb_write(32'h00000014, 32'h00000001);
        status = 32'b0;
        for (poll = 0; poll < 80; poll = poll + 1) begin
            wb_read(32'h00000018, status);
            if (status[0]) poll = 80;
        end
        if (!status[0] || status[1] || !status[2] || status[3] || status[6:4] != 3'd7)
            $fatal(1, "N2S BIST failed or timed out: status=%08h", status);
        if (user_irq[2] !== 1'b1) $fatal(1, "N2S BIST-complete interrupt did not assert");
        $display("PASS: 8-vector N2S built-in functional self-test");

        wb_write(32'h00000014, 32'h00000002);
        wb_read(32'h00000018, status);
        if (status !== 32'b0) $fatal(1, "N2S BIST status did not clear: %08h", status);

        $display("PASS: Caravel Wishbone inference and BIST regressions");
        $finish;
    end
endmodule
\`default_nettype wire
