#pragma once
#include "unav_vio/data/data_contracts.hpp"
inline unav_vio::data::CalibrationSnapshot calibration(double scale) {
unav_vio::data::CalibrationSnapshot c;
c.version = 2;
c.camera0.frame = unav_vio::data::FrameId::Camera0;
c.camera0.image_width = 816 * scale;
c.camera0.image_height = 608 * scale;
c.camera0.fx = 771.5375408897963 * scale;
c.camera0.fy = 765.9130112932302 * scale;
c.camera0.cx = 407.0124389477689 * scale;
c.camera0.cy = 301.35623908415045 * scale;
c.camera0.distortion = {0.11318380989175271,-0.4176784827428562,0.0004529698644480761,-0.001432864303992695};
c.camera1.frame = unav_vio::data::FrameId::Camera1;
c.camera1.image_width = 816 * scale;
c.camera1.image_height = 608 * scale;
c.camera1.fx = 769.1004127764452 * scale;
c.camera1.fy = 764.2767209201751 * scale;
c.camera1.cx = 405.4112301998698 * scale;
c.camera1.cy = 307.51813013807765 * scale;
c.camera1.distortion = {0.12554871456319217,-0.3975475630576662,-0.0008943656856485758,-0.002572571612837605};
c.R_BC0 << 0.003365964237127231,-0.013799961852868966,0.9998991105794697,-0.9999827277606393,0.004771257760663798,0.003432095536604752,-0.004818139178713451,-0.9998933923935295,-0.013783663613636192;
c.R_BC1 << 0.011144479325011091,-0.015637225610071782,0.9998156218802519,-0.9998077380360542,0.015958201503281356,0.011393979463276853,-0.01613342938755719,-0.9997503753337631,-0.015456373319647627;
c.p_BC0 << 0.0476,0.0325,0.05842;
c.p_BC1 << 0.04866496658035436,-0.03299809508999742,0.05694101891158907;
c.imu_noise.sigma_a = 0.02;
c.imu_noise.sigma_g = 0.002;
c.imu_noise.sigma_ba = 0.0002;
c.imu_noise.sigma_bg = 2e-05;
c.imu_noise.g = 9.81;
return c;
}
