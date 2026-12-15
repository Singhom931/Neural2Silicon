# Neural2Silicon Caravel macro constraints.
# Macro ports are wb_*, la_*, io_*[15:0], and irq[2:0].
# The independent Caravel user_clock2 is not used; inference runs on wb_clk_i.
current_design n2s_caravel_user_project

create_clock -name clk -period 25.000 [get_ports {wb_clk_i}]
set_clock_transition 0.150 [get_clocks {clk}]
set_clock_uncertainty 0.250 [get_clocks {clk}]
set_propagated_clock [get_clocks {clk}]

set_max_transition 1.500 [current_design]
set_max_capacitance 0.200 [current_design]
set_max_fanout 6 [current_design]

# Wishbone and logic-analyzer controls/data are synchronous to wb_clk_i.
set_input_delay -max 3.0 -clock [get_clocks {clk}] [get_ports {wbs_stb_i wbs_cyc_i wbs_we_i}]
set_input_delay -min 0.2 -clock [get_clocks {clk}] [get_ports {wbs_stb_i wbs_cyc_i wbs_we_i}]
set_input_delay -max 3.5 -clock [get_clocks {clk}] [get_ports {wbs_sel_i[*] wbs_adr_i[*] wbs_dat_i[*]}]
set_input_delay -min 0.3 -clock [get_clocks {clk}] [get_ports {wbs_sel_i[*] wbs_adr_i[*] wbs_dat_i[*]}]
set_input_delay -max 2.0 -clock [get_clocks {clk}] [get_ports {la_data_in[*] la_oenb[*]}]
set_input_delay -min 0.2 -clock [get_clocks {clk}] [get_ports {la_data_in[*] la_oenb[*]}]
set_input_delay -max 4.0 -clock [get_clocks {clk}] [get_ports {io_in[*]}]
set_input_delay -min 0.5 -clock [get_clocks {clk}] [get_ports {io_in[*]}]

# Reset is asynchronous active-high at the Caravel boundary.
set_false_path -from [get_ports {wb_rst_i}]

set_output_delay -max 3.5 -clock [get_clocks {clk}] [get_ports {wbs_dat_o[*]}]
set_output_delay -min 0.5 -clock [get_clocks {clk}] [get_ports {wbs_dat_o[*]}]
set_output_delay -max 4.0 -clock [get_clocks {clk}] [get_ports {wbs_ack_o}]
set_output_delay -min 0.5 -clock [get_clocks {clk}] [get_ports {wbs_ack_o}]
set_output_delay -max 2.0 -clock [get_clocks {clk}] [get_ports {la_data_out[*]}]
set_output_delay -min 0.3 -clock [get_clocks {clk}] [get_ports {la_data_out[*]}]
set_output_delay -max 0.7 -clock [get_clocks {clk}] [get_ports {irq[*]}]
set_output_delay -min 0.0 -clock [get_clocks {clk}] [get_ports {irq[*]}]
set_output_delay -max 5.0 -clock [get_clocks {clk}] [get_ports {io_out[*] io_oeb[*]}]
set_output_delay -min 0.5 -clock [get_clocks {clk}] [get_ports {io_out[*] io_oeb[*]}]

set_load 0.190 [all_outputs]
