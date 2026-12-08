#
# @file
#

set(LINK_LIBRARIES pvparallelview)

add_squey_compile_test(zoomed_parallel_view LINKS ${LINK_LIBRARIES} FILES zoomed_parallel_view.cpp)
add_squey_compile_test(zoomable_drawing_area_test LINKS ${LINK_LIBRARIES} FILES zoomable_drawing_area_test.cpp)

add_squey_compile_test(Tquadtree_impl LINKS ${LINK_LIBRARIES} FILES quadtree_impl.cpp)
add_squey_test(Tquadtree_impl Tquadtree_impl 10 10)

add_squey_compile_test(Thitgraph-buffer LINKS ${LINK_LIBRARIES} FILES hitgraph-buffer.cpp)
add_squey_test(Thitgraph-buffer Thitgraph-buffer)

add_squey_compile_test(Thitgraph_kernels_agree LINKS ${LINK_LIBRARIES} FILES hitgraph_kernels_agree.cpp)
add_squey_test(Thitgraph_kernels_agree Thitgraph_kernels_agree)

add_squey_compile_test(Tseries_renderers_agree LINKS ${LINK_LIBRARIES} FILES series_renderers_agree.cpp)
add_squey_test(Tseries_renderers_agree Tseries_renderers_agree)
add_bench(series_render_bench LINKS ${LINK_LIBRARIES} FILES series_render_bench.cpp)

add_squey_compile_test(Tpview_zone_tree_dump_load LINKS ${LINK_LIBRARIES} FILES zone_tree_dump_load.cpp)
add_squey_test(Tpview_zone_tree_dump_load Tpview_zone_tree_dump_load 0 50 2)

add_squey_compile_test(Tpview_quadtree_dump_load LINKS ${LINK_LIBRARIES} FILES quadtree_dump_load.cpp)
add_squey_test(Tpview_quadtree_dump_load Tpview_quadtree_dump_load 1000000 42)

add_squey_compile_test(Tpview_zoomed_zone_tree_dump_load LINKS ${LINK_LIBRARIES} FILES zoomed_zone_tree_dump_load.cpp)
add_squey_test(Tpview_zoomed_zone_tree_dump_load Tpview_zoomed_zone_tree_dump_load 0 100 2)

add_squey_compile_test(Tpview_square_selection LINKS ${LINK_LIBRARIES} FILES square_selection.cpp)
add_squey_test(Tpview_square_selection Tpview_square_selection)
add_bench(Tpview_square_selection LINKS ${LINK_LIBRARIES} FILES square_selection.cpp)

add_squey_compile_test(Tpview_zone_tree_create LINKS ${LINK_LIBRARIES} FILES zone_tree_create.cpp)
add_squey_test(Tpview_zone_tree_create Tpview_zone_tree_create)
add_bench(Tpview_zone_tree_create LINKS ${LINK_LIBRARIES} FILES zone_tree_create.cpp)

add_squey_compile_test(Tpview_axis_end_labels LINKS ${LINK_LIBRARIES} FILES axis_end_labels.cpp)
add_squey_test(Tpview_axis_end_labels Tpview_axis_end_labels)
add_squey_compile_test(Tpview_scene_outlived_by_context LINKS ${LINK_LIBRARIES} FILES scene_outlived_by_context.cpp)
add_squey_test(Tpview_scene_outlived_by_context Tpview_scene_outlived_by_context)
add_squey_compile_test(Tpview_selection_rectangle_undo LINKS ${LINK_LIBRARIES} pvguiqt FILES selection_rectangle_undo.cpp)
add_squey_test(Tpview_selection_rectangle_undo Tpview_selection_rectangle_undo)
add_squey_compile_test(Tpview_lines_by_density LINKS ${LINK_LIBRARIES} FILES lines_by_density.cpp)
add_squey_test(Tpview_lines_by_density Tpview_lines_by_density)
add_squey_compile_test(Tpview_zoomed_view_rescaled LINKS ${LINK_LIBRARIES} FILES zoomed_view_rescaled.cpp)
add_squey_test(Tpview_zoomed_view_rescaled Tpview_zoomed_view_rescaled)
add_squey_compile_test(Tpview_rescaled_off_gui_thread LINKS ${LINK_LIBRARIES} FILES rescaled_off_gui_thread.cpp)
add_squey_test(Tpview_rescaled_off_gui_thread Tpview_rescaled_off_gui_thread)
add_squey_compile_test(Tseries_tree_selection LINKS ${LINK_LIBRARIES} FILES series_tree_selection.cpp)
add_squey_test(Tseries_tree_selection Tseries_tree_selection)
add_squey_compile_test(Tseries_tree_context_menu LINKS ${LINK_LIBRARIES} FILES series_tree_context_menu.cpp)
add_squey_test(Tseries_tree_context_menu Tseries_tree_context_menu)
add_squey_compile_test(Tseries_cursor_values LINKS ${LINK_LIBRARIES} Qt6::Test FILES series_cursor_values.cpp)
add_squey_test(Tseries_cursor_values Tseries_cursor_values)
add_squey_compile_test(Tseries_selected_only LINKS ${LINK_LIBRARIES} Qt6::Test FILES series_selected_only.cpp)
add_squey_test(Tseries_selected_only Tseries_selected_only)
add_squey_compile_test(Tseries_date_range_formatter LINKS ${LINK_LIBRARIES} FILES series_date_range_formatter.cpp)
add_squey_test(Tseries_date_range_formatter Tseries_date_range_formatter)
add_squey_compile_test(Tseries_ordinate_label LINKS ${LINK_LIBRARIES} FILES series_ordinate_label.cpp)
add_squey_test(Tseries_ordinate_label Tseries_ordinate_label)
add_squey_compile_test(Tseries_shown_series LINKS ${LINK_LIBRARIES} Qt6::Test FILES series_shown_series.cpp)
add_squey_test(Tseries_shown_series Tseries_shown_series)

add_squey_compile_test(Tpview_scatter_thumbnail_orientation LINKS ${LINK_LIBRARIES} FILES scatter_thumbnail_orientation.cpp)
add_squey_test(Tpview_scatter_thumbnail_orientation Tpview_scatter_thumbnail_orientation)
add_squey_compile_test(Tpview_scatter_thumbnails_scroll LINKS ${LINK_LIBRARIES} Qt6::Test FILES scatter_thumbnails_scroll.cpp)
add_squey_test(Tpview_scatter_thumbnails_scroll Tpview_scatter_thumbnails_scroll)
# A configuration directory of its own, for the thumbnail size it reads.
set_property(TEST SQUEY_TEST_Tpview_scatter_thumbnails_scroll APPEND PROPERTY
	ENVIRONMENT "SQUEY_CONFIG_DIR=scatter_thumbnails_scroll_config")
add_squey_compile_test(Tpview_scatter_thumbnails_ranking LINKS ${LINK_LIBRARIES} Qt6::Test FILES scatter_thumbnails_ranking.cpp)
add_squey_test(Tpview_scatter_thumbnails_ranking Tpview_scatter_thumbnails_ranking)

add_squey_compile_test(Tpview_zone_tree_filter LINKS ${LINK_LIBRARIES} FILES zone_tree_filter.cpp)
add_squey_test(Tpview_zone_tree_filter Tpview_zone_tree_filter)
add_bench(Tpview_zone_tree_filter LINKS ${LINK_LIBRARIES} FILES zone_tree_filter.cpp)

add_squey_compile_test(Tpview_zone_tree_bci_codes LINKS ${LINK_LIBRARIES} FILES zone_tree_bci_codes.cpp)
add_squey_test(Tpview_zone_tree_bci_codes Tpview_zone_tree_bci_codes)

add_squey_compile_test(Topencl_build_test LINKS ${LINK_LIBRARIES} FILES opencl_build_test.cpp)
add_squey_test(Topencl_build_test Topencl_build_test)

add_squey_compile_test(Topencl_cpu_device LINKS ${LINK_LIBRARIES} FILES opencl_cpu_device.cpp)
add_squey_test(Topencl_cpu_device Topencl_cpu_device)
add_squey_compile_test(Topencl_qt_platform LINKS ${LINK_LIBRARIES} FILES opencl_qt_platform.cpp)
add_squey_test(Topencl_qt_platform Topencl_qt_platform)
# A configuration directory of its own, for the setting it saves.
set_property(TEST SQUEY_TEST_Topencl_qt_platform APPEND PROPERTY
	ENVIRONMENT "SQUEY_CONFIG_DIR=opencl_qt_platform_config")

# Linux only, the driver it loads being built there only (see the tests of libpvkernel).
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
	add_squey_compile_test(Topencl_gpu_fallback LINKS ${LINK_LIBRARIES} FILES opencl_gpu_fallback.cpp)
	target_compile_definitions(SQUEY_TEST_Topencl_gpu_fallback PRIVATE
		SQUEY_TEST_OPENCL_ICD=\"$<TARGET_FILE:squey_test_opencl_icd>\")
	add_dependencies(SQUEY_TEST_Topencl_gpu_fallback squey_test_opencl_icd)
	add_squey_test(Topencl_gpu_fallback Topencl_gpu_fallback)
endif()

add_squey_compile_test(Topencl_render LINKS ${LINK_LIBRARIES} FILES opencl_render.cpp bci_helpers.cpp)
add_squey_test(Topencl_render Topencl_render)

add_squey_compile_test(Tpview_backend_drain LINKS ${LINK_LIBRARIES} FILES backend_drain.cpp bci_helpers.cpp)
add_squey_test(Tpview_backend_drain Tpview_backend_drain)

add_squey_compile_test(Tpview_prebuilt_kernels LINKS ${LINK_LIBRARIES} FILES prebuilt_kernels.cpp)
# Not on Windows, where PortableCL takes seconds to build each of the kernels
# this test has it build, for code that does not depend on the platform.
if (NOT WIN32)
	add_squey_test(Tpview_prebuilt_kernels Tpview_prebuilt_kernels)
endif()

add_squey_compile_test(bcicodes_opencl LINKS ${LINK_LIBRARIES} FILES bcicodes_opencl.cpp bci_helpers.cpp)
add_bench(bcicodes_opencl LINKS ${LINK_LIBRARIES} FILES bcicodes_opencl.cpp bci_helpers.cpp)

qt6_wrap_cpp(LINES_VIEW_MOC_SRC lines_view_dropped_renderings.h OPTIONS)
add_squey_compile_test(Tpview_lines_view_dropped_renderings LINKS ${LINK_LIBRARIES} FILES ${LINES_VIEW_MOC_SRC} lines_view_dropped_renderings.cpp)
add_squey_test(Tpview_lines_view_dropped_renderings Tpview_lines_view_dropped_renderings)

add_squey_compile_test(Trendering_pipeline_base LINKS ${LINK_LIBRARIES} FILES rendering_pipeline_base.cpp)
add_squey_test(Trendering_pipeline_base Trendering_pipeline_base 1000)
add_bench(rendering_pipeline_base LINKS ${LINK_LIBRARIES} FILES rendering_pipeline_base.cpp)

add_squey_compile_test(Tseries_zoomer LINKS ${LINK_LIBRARIES} FILES series_zoomer.cpp)
#add_squey_test(Tseries_zoomer Tseries_zoomer)
add_bench(series_zoomer LINKS ${LINK_LIBRARIES} FILES series_zoomer.cpp)

file(RELATIVE_PATH REL_TEST_DIR ${squey_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR})
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/CTestTestfile.cmake DESTINATION "tests/${REL_TEST_DIR}" COMPONENT tests)
