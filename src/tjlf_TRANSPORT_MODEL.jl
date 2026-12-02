"""
    tjlf_TM(inputs::InputTJLF{T},satParams::SaturationParameters{T},outputHermite::OutputHermite{T}) where T<:Real

parameters:
    inputs::InputTJLF{T}                - InputTJLF struct constructed in tjlf_read_input.jl
    satParams::SaturationParameters{T}  - SaturationParameters struct constructed in tjlf_geometry.jl
    outputHermite::OutputHermite{T}     - OutputHermite struct constructed in tjlf_hermite.jl

outputs (named tuple):
    QL_weights                          - 5d array of QL weights (field, species, mode, ky, type),
                                          type: (particle, energy, torodial stress, parallel stress, exchange)
    firstPass_eigenvalue                - 3d array of eigenvalues (mode, ky, type), type: (gamma, frequency)
    secondPass_eigenvalue               - 3d array of second pass eigenvalues (mode, ky, type), type: (gamma, frequency)
    field_weight_out                    - 4d array of field weights (field, basis, mode, ky)
    phi_bar_matrix                      - 2d array of phi_bar values (mode, ky), only meaningful for SAT_RULE=0

description:
    Main transport model function.
    Calls linear TGLF over a spectrum of ky's and computes spectral integrals of field, intensity, and fluxes.
"""
function tjlf_TM(inputs::TJLF.InputTJLF{T}, satParams::SaturationParameters{T}, outputHermite::OutputHermite{T}; use_gpu::Bool=false) where T<:Real

    alpha_quench_in = inputs.ALPHA_QUENCH
    vexb_shear_s = inputs.VEXB_SHEAR * inputs.SIGN_IT
    ns = inputs.NS
    nmodes = inputs.NMODES
    ky_spect = inputs.KY_SPECTRUM
    nbasis = inputs.NBASIS_MAX
    nky = length(ky_spect)

    original_iflux = inputs.IFLUX

    # Output arrays
    firstPass_eigenvalue = zeros(T, nmodes, nky, 2)
    secondPass_eigenvalue = zeros(T, nmodes, nky, 2)  # Separate array for second pass results
    QL_weights = zeros(T, 3, ns, nmodes, nky, 5)
    field_weight_out = zeros(Complex{T}, 3, nbasis, nmodes, nky)
    phi_bar_matrix = inputs.SAT_RULE == 0 ? zeros(T, nmodes, nky) : Matrix{T}(undef, 0, 0)

    # Which ky a width search in this run found stable (a Vector{Bool}, not a BitVector, so that threads can write
    # their own element); see the end of this function.
    stable = fill(false, nky)

    if alpha_quench_in != 0.0 || vexb_shear_s == 0.0
        Threads.@threads for ky_index in eachindex(ky_spect)
            local_inputs = minimal_scalar_copy(inputs)
            onePass!(local_inputs, satParams, outputHermite, vexb_shear_s,
                     firstPass_eigenvalue, QL_weights, ky_index, field_weight_out;
                     phi_bar_matrix, stable, use_gpu=use_gpu)
        end
        # No second pass needed for single-pass cases
        secondPass_eigenvalue .= firstPass_eigenvalue

    elseif !inputs.FIND_WIDTH
        inputs.IFLUX = false
        Threads.@threads for ky_index in eachindex(ky_spect)
            local_inputs = minimal_scalar_copy(inputs)
            widthPass!(local_inputs, satParams, outputHermite, firstPass_eigenvalue, ky_index; stable, use_gpu=use_gpu)
        end
        # Initialize secondPass_eigenvalue with firstPass results before spectral shift
        secondPass_eigenvalue .= firstPass_eigenvalue
        
        # Calculate spectral shift and run second pass
        kx0_e = calculate_spectral_shift(inputs, satParams, firstPass_eigenvalue)
        inputs.IFLUX = true
        Threads.@threads for ky_index in eachindex(ky_spect)
            local_inputs = minimal_scalar_copy(inputs)
            secondPass!(local_inputs, satParams, outputHermite, kx0_e[ky_index],
                        firstPass_eigenvalue, secondPass_eigenvalue, QL_weights, ky_index, field_weight_out;
                        phi_bar_matrix, use_gpu=use_gpu)
        end

    else
        inputs.WIDTH_SPECTRUM .= inputs.WIDTH
        inputs.IFLUX = false
        Threads.@threads for ky_index in eachindex(ky_spect)
            local_inputs = minimal_scalar_copy(inputs)
            firstPass!(local_inputs, satParams, outputHermite, firstPass_eigenvalue, ky_index; stable, use_gpu=use_gpu)
        end
        # Initialize secondPass_eigenvalue with firstPass results before spectral shift
        secondPass_eigenvalue .= firstPass_eigenvalue
        
        # Calculate spectral shift and run second pass
        kx0_e = calculate_spectral_shift(inputs, satParams, firstPass_eigenvalue)
        inputs.IFLUX = true
        Threads.@threads for ky_index in eachindex(ky_spect)
            local_inputs = minimal_scalar_copy(inputs)
            secondPass!(local_inputs, satParams, outputHermite, kx0_e[ky_index],
                        firstPass_eigenvalue, secondPass_eigenvalue, QL_weights, ky_index, field_weight_out;
                        phi_bar_matrix, use_gpu=use_gpu)
        end
    end

    inputs.IFLUX = original_iflux
    inputs.EIGEN_SPECTRUM .= firstPass_eigenvalue[1,:,1] .+ firstPass_eigenvalue[1,:,2] .* im

    # The width search leaves the eigenvalues of a ky it finds stable at zero (so its fluxes are zero too) and resets
    # its width to WIDTH, so the widths alone do not say which ky were stable: a run with FIND_WIDTH = false would solve such a
    # ky at WIDTH, possibly find it unstable, and not reproduce this run. Negate its width instead; a run with
    # FIND_WIDTH = false searches a ky with a negative width again (onePass!, widthPass!).
    for ky_index in findall(stable)
        inputs.WIDTH_SPECTRUM[ky_index] = -abs(inputs.WIDTH_SPECTRUM[ky_index])
    end

    if inputs.SAT_RULE == 0
        @debug "Using SAT0 means the return value of TM is not the QL weights, but actually flux_spectrum_out = QL_weights * phi_bar_out. Notice the difference near LS return statement."
    end

    return (
        QL_weights           = QL_weights,
        firstPass_eigenvalue  = firstPass_eigenvalue,
        secondPass_eigenvalue = secondPass_eigenvalue,
        field_weight_out      = field_weight_out,
        phi_bar_matrix        = phi_bar_matrix,
    )
end

"""
    calculate_spectral_shift(inputs::InputTJLF{T}, satParams::SaturationParameters{T}, firstPass_eigenvalue::Array{T,3}) where T<:Real

Helper function to calculate spectral shift parameters. 
For SAT_RULE=2&3, calculates zonal mixing parameters from first pass eigenvalues and passes them to xgrid_functions_geo.
For SAT_RULE=1, uses the original behavior without zonal mixing parameters.

Returns:
    kx0_e - spectral shift array for all ky values
"""
function calculate_spectral_shift(inputs::InputTJLF{T}, satParams::SaturationParameters{T}, firstPass_eigenvalue::Array{T,3}) where T<:Real
    # CRITICAL FIX: For SAT_RULE=2 and SAT_RULE=3, calculate zonal mixing parameters from first pass
    # and pass them to xgrid_functions_geo for proper spectral shift calculation
    if inputs.SAT_RULE == 2 || inputs.SAT_RULE == 3
        # Calculate zonal mixing parameters from first pass eigenvalues
        most_unstable_gamma_first_pass = firstPass_eigenvalue[1, :, 1]
        vzf_out_first_pass, kymax_out_first_pass, jmax_out_first_pass = get_zonal_mixing(inputs, satParams, most_unstable_gamma_first_pass)            
        # Use these parameters in spectral shift calculation
        kx0_e = xgrid_functions_geo(inputs, satParams, firstPass_eigenvalue[:,:,1]; 
                                    vzf_out_param=vzf_out_first_pass, 
                                    kymax_out_param=kymax_out_first_pass)
    else
        # For SAT_RULE=1, use the original behavior
        kx0_e = xgrid_functions_geo(inputs, satParams, firstPass_eigenvalue[:,:,1])
    end
    
    return kx0_e
end

#----------------------------------------------------------------------------------------------------------------------------
#----------------------------------------------------------------------------------------------------------------------------
#----------------------------------------------------------------------------------------------------------------------------
#----------------------------------------------------------------------------------------------------------------------------
#----------------------------------------------------------------------------------------------------------------------------
#----------------------------------------------------------------------------------------------------------------------------

"""
    onePass!(inputs::InputTJLF{T}, satParams::SaturationParameters{T}, outputHermite::OutputHermite{T},vexb_shear_s::T,eigenvalue_spectrum_out::Array{T,3}, QL_weights::Array{T,5}, ky_index::Int) where T<:Real

parameters:
    inputs::InputTJLF{T}                - InputTJLF struct constructed in tjlf_read_input.jl
    satParams::SaturationParameters{T}  - SaturationParameters struct constructed in tjlf_geometry.jl
    outputHermite::OutputHermite{T}     - OutputHermite struct constructed in tjlf_hermite.jl
    vexb_shear_s::T                     - exb value, VEXB_SHEAR*SIGN_IT from input.tglf file
    eigenvalue_spectrum_out::Array{T,3} - eigenvalue output array (mode, ky, type)
    QL_weights::Array{T,5}              - QL weights output array (field, species, mode, ky, type)
    ky_index::Int                       - index used for multithreading

outputs (writen to, not outputed):
    QL_weights                          - 5d array of QL weights (field, species, mode, ky, type),
                                          type: (particle, energy, torodial stress, parallel stress, exchange)
    eigenvalue_spectrum_out             - 3d array of eigenvalues (mode, ky, type)
                                          type: (gamma, frequency)

description:
    calculate both eigenvalues and fluxes on firstPass if vexb_shear = 0 or alpha_quench != 0, no secondPass
"""
function onePass!(inputs::InputTJLF{T}, satParams::SaturationParameters{T}, outputHermite::OutputHermite{T},
    vexb_shear_s::T,
    eigenvalue_spectrum_out::Array{T,3}, QL_weights::Array{T,5}, ky_index::Int, field_weight_out::Array{Complex{T},4};
    phi_bar_matrix::Matrix{T} = Matrix{T}(undef, 0, 0), stable::Union{Nothing,Vector{Bool}}=nothing,
    use_gpu::Bool=false) where T<:Real

    ns = inputs.NS
    ns0 = ifelse(inputs.ADIABATIC_ELEC, 2, 1)

    # increment through the ky_spectrum and find the width/eigenvalues of each ky
    ky = inputs.KY_SPECTRUM[ky_index]
    phi_bar_out = T[]

    # A ky marked stable by an earlier width search has no width to reuse: search it again (see tjlf_TM)
    if(inputs.FIND_WIDTH || inputs.WIDTH_SPECTRUM[ky_index] < 0)
        inputs.IFLUX = false
        if(inputs.NEW_EIKONAL)
            # println("this is 1")
            nmodes_out, gamma_nb_min_out,
            gamma_out, freq_out,
            particle_QL_out, energy_QL_out, stress_tor_QL_out, stress_par_QL_out, exchange_QL_out,
            phi_bar_out = tjlf_max(inputs, satParams, outputHermite, ky, vexb_shear_s, ky_index; stable, use_gpu=use_gpu)
        else
            error("NOT IMPLEMENTED YET -DSUN")
        end
    else
        inputs.IFLUX = true
        # use new nbasis value
        nbasis = inputs.NBASIS_MAX
        gamma_nb_min_out = NaN
        # println("this is XII")
        nmodes_out, gamma_out, freq_out,
        particle_QL_out,energy_QL_out,stress_tor_QL_out,stress_par_QL_out,exchange_QL_out,
        ft_test, local_fwo, phi_bar_out = tjlf_LS(inputs, satParams, outputHermite, ky, nbasis, vexb_shear_s, ky_index; use_gpu=use_gpu)
        field_weight_out[:,:,1:nmodes_out,ky_index] .= local_fwo

        if(inputs.USE_INBOARD_DETRAPPED && inputs.IBRANCH==-1) # check for inward ballooning modes
            b_geo = satParams.B_geo
            Bmax,_ = findmax(b_geo)
            Bmin,_ = findmin(b_geo)
            modB_test = 0.5*(Bmax + Bmin)/Bmin
            if(ft_test > modB_test)
                ft_min = 0.01
                outputGeo = xgrid_functions_geo(inputs, satParams, outputHermite, ky, ky_index; kx0_e)
                outputGeo.fts .= ft_min
                @warn "NOT TESTED TM.jl ln 144"
                # println("this is XIII")
                nmodes_out, gamma_out, freq_out,
                particle_QL_out,energy_QL_out,stress_tor_QL_out,stress_par_QL_out,exchange_QL_out,
                _, local_fwo, phi_bar_out = tjlf_LS(inputs, satParams, outputHermite, ky, nbasis, vexb_shear_s, ky_index;outputGeo, use_gpu=use_gpu)
                field_weight_out[:,:,1:nmodes_out,ky_index] .= local_fwo
            end
        end
    end

    unstable = true
    gamma_max = findmax(gamma_out)[1] # this covers ibranch=-1,0
    if(gamma_max == 0.0 || gamma_nb_min_out == 0.0) unstable = false end

    if(unstable)
        eigenvalue_spectrum_out[1:nmodes_out,ky_index,1] .= gamma_out[1:nmodes_out]
        eigenvalue_spectrum_out[1:nmodes_out,ky_index,2] .= freq_out[1:nmodes_out]
        QL_weights[:,ns0:ns,1:nmodes_out,ky_index,1] .= particle_QL_out[:,ns0:ns,1:nmodes_out]
        QL_weights[:,ns0:ns,1:nmodes_out,ky_index,2] .= energy_QL_out[:,ns0:ns,1:nmodes_out]
        QL_weights[:,ns0:ns,1:nmodes_out,ky_index,3] .= stress_tor_QL_out[:,ns0:ns,1:nmodes_out]
        QL_weights[:,ns0:ns,1:nmodes_out,ky_index,4] .= stress_par_QL_out[:,ns0:ns,1:nmodes_out]
        QL_weights[:,ns0:ns,1:nmodes_out,ky_index,5] .= exchange_QL_out[:,ns0:ns,1:nmodes_out]
        if !isempty(phi_bar_matrix) && !isempty(phi_bar_out)
            phi_bar_matrix[1:nmodes_out,ky_index] .= vec(phi_bar_out)
        end
    end

end

#----------------------------------------------------------------------------------------------------------------------------
#----------------------------------------------------------------------------------------------------------------------------
#----------------------------------------------------------------------------------------------------------------------------
#----------------------------------------------------------------------------------------------------------------------------
#----------------------------------------------------------------------------------------------------------------------------
#----------------------------------------------------------------------------------------------------------------------------
"""
    firstPass(inputs::InputTJLF{T}, satParams::SaturationParameters{T}, outputHermite::OutputHermite{T}, firstPass_eigenvalue::Array{T,3}, ky_index::Int) where T<:Real

parameters:
    inputs::InputTJLF{T}                - InputTJLF struct constructed in tjlf_read_input.jl
    satParams::SaturationParameters{T}  - SaturationParameters struct constructed in tjlf_geometry.jl
    outputHermite::OutputHermite{T}     - OutputHermite struct constructed in tjlf_hermite.jl
    firstPass_eigenvalue::Array{T,3}    - eigenvalue output array (mode, ky, type)
    ky_index::Int                       - index used for multithreading

outputs (writen to, not outputed):
    firstPass_eigenvalue                - 3d array of eigenvalues (mode, ky, type)
                                          type: (gamma, frequency)

    stable                              - (keyword) if given, `stable[ky_index]` is set to whether the width search
                                          found this ky stable

description:
    calculate the widths and eigenvalues with vexb_shear = 0.0
"""
function firstPass!(inputs::InputTJLF{T}, satParams::SaturationParameters{T}, outputHermite::OutputHermite{T}, firstPass_eigenvalue::Array{T,3}, ky_index::Int;
    stable::Union{Nothing,Vector{Bool}}=nothing, use_gpu::Bool=false) where T<:Real

    # increment through the ky_spectrum and find the width/eigenvalues of each k
    ky = inputs.KY_SPECTRUM[ky_index]

    if(inputs.NEW_EIKONAL) # not sure what this is -DSUN
        # println("this is 1")
        nmodes_out, gamma_nb_min_out,
        gamma_out, freq_out,
        _,_,_,_,_ = tjlf_max(inputs, satParams, outputHermite, ky, zero(T), ky_index; stable, use_gpu=use_gpu)
    else
        error("NOT IMPLEMENTED YET -DSUN")
    end

    unstable = true
    gamma_max = findmax(gamma_out)[1] # this covers ibranch=-1,0
    if(gamma_max == 0.0 || gamma_nb_min_out == 0.0) unstable = false end

    if(unstable)
        firstPass_eigenvalue[1:nmodes_out,ky_index,1] .= gamma_out[1:nmodes_out]
        firstPass_eigenvalue[1:nmodes_out,ky_index,2] .= freq_out[1:nmodes_out]
    end

end

#----------------------------------------------------------------------------------------------------------------------------
#----------------------------------------------------------------------------------------------------------------------------
#----------------------------------------------------------------------------------------------------------------------------
#----------------------------------------------------------------------------------------------------------------------------
#----------------------------------------------------------------------------------------------------------------------------
#----------------------------------------------------------------------------------------------------------------------------
"""
    widthPass(inputs::InputTJLF{T}, satParams::SaturationParameters{T}, outputHermite::OutputHermite{T}, firstPass_eigenvalue::Array{T,3}, ky_index::Int) where T<:Real

parameters:
    inputs::InputTJLF{T}                - InputTJLF struct constructed in tjlf_read_input.jl
    satParams::SaturationParameters{T}  - SaturationParameters struct constructed in tjlf_geometry.jl
    outputHermite::OutputHermite{T}     - OutputHermite struct constructed in tjlf_hermite.jl
    firstPass_eigenvalue::Array{T,3}    - eigenvalue output array (mode, ky, type)
    ky_index::Int                       - index used for multithreading

outputs (writen to, not outputed):
    firstPass_eigenvalue                - 3d array of eigenvalues (mode, ky, type)
                                          type: (gamma, frequency)

    stable                              - (keyword) passed to `firstPass!` for a ky marked stable

description:
    calculate the eigenvalues to calculate the spectral shift (kx0_e) on secondPass, at the stored widths; a ky
    marked stable by an earlier width search (negative width) is searched again with `firstPass!`
"""
function widthPass!(inputs::InputTJLF{T}, satParams::SaturationParameters{T}, outputHermite::OutputHermite{T}, firstPass_eigenvalue::Array{T,3}, ky_index::Int;
    stable::Union{Nothing,Vector{Bool}}=nothing, use_gpu::Bool=false) where T<:Real

    if(!inputs.NEW_EIKONAL)
        error("not sure what this flag is -DSUN")
    end

    # increment through the ky/width spectrum
    ky = inputs.KY_SPECTRUM[ky_index]
    # A ky marked stable by an earlier width search has no width to reuse: search it again, as that search's first
    # pass did (see tjlf_TM)
    if inputs.WIDTH_SPECTRUM[ky_index] < 0
        firstPass!(inputs, satParams, outputHermite, firstPass_eigenvalue, ky_index; stable, use_gpu)
        return
    end

    # calculate the eigenvalues with no shear
    nbasis = inputs.NBASIS_MAX
    nmodes_out, gamma_out, freq_out,
    _,_,_,_,_,ft_test,_,_ = tjlf_LS(inputs, satParams, outputHermite, ky, nbasis, zero(T), ky_index; use_gpu=use_gpu)

    if(inputs.IBRANCH==-1) # check for inward ballooning modes
        if(inputs.USE_INBOARD_DETRAPPED) ####### find ft_test and modB_test
            if(inputs.USE_INBOARD_DETRAPPED)
                b_geo = satParams.B_geo
                Bmax,_ = findmax(b_geo)
                Bmin,_ = findmin(b_geo)
                modB_test = 0.5*(Bmax + Bmin)/Bmin
                if(ft_test > modB_test)
                    ft_min = 0.01
                    outputGeo = xgrid_functions_geo(inputs, satParams, outputHermite, ky, ky_index; kx0_e)
                    outputGeo.fts .= ft_min
                    @warn "NOT TESTED max.jl ln 302"
                    # println("this is XIII")
                    nmodes_out, gamma_out, freq_out,
                    _,_,_,_,_,_,_,_ = tjlf_LS(inputs, satParams, outputHermite, ky, nbasis, vexb_shear_s, ky_index;outputGeo, use_gpu=use_gpu)
                end
            end
        end
    end

    unstable = true
    gamma_max = findmax(gamma_out)[1] # this covers ibranch=-1,0
    if(gamma_max == 0.0) unstable = false end ############################ deleted gammma_nb_min_out ############################

    if(unstable)
        firstPass_eigenvalue[1:nmodes_out,ky_index,1] .= gamma_out[1:nmodes_out]
        firstPass_eigenvalue[1:nmodes_out,ky_index,2] .= freq_out[1:nmodes_out]
    end

end
#----------------------------------------------------------------------------------------------------------------------------
#----------------------------------------------------------------------------------------------------------------------------
#----------------------------------------------------------------------------------------------------------------------------
#----------------------------------------------------------------------------------------------------------------------------
#----------------------------------------------------------------------------------------------------------------------------
#----------------------------------------------------------------------------------------------------------------------------

"""
    secondPass!(inputs::InputTJLF{T},satParams::SaturationParameters{T},outputHermite::OutputHermite{T},kx0_e::T,firstPass_eigenvalue::Array{T,3}, QL_weights::Array{T,5}, ky_index::Int) where T<:Real

parameters:
    inputs::InputTJLF{T}                - InputTJLF struct constructed in tjlf_read_input.jl
    satParams::SaturationParameters{T}  - SaturationParameters struct constructed in tjlf_geometry.jl
    outputHermite::OutputHermite{T}     - OutputHermite struct constructed in tjlf_hermite.jl
    kx0_e::T                            - spectral shift calculated using first/width pass eigenvalues
    firstPass_eigenvalue::Array{T,3}    - array of eigenvalues found in first pass
    QL_weights::Array{T,5}              - QL weights output array (field, species, mode, ky, type)
    ky_index::Int                       - index used for multithreading

outputs (writen to, not outputed):
    QL_weights                          - 5d array of QL weights (field, species, mode, ky, type),
                                          type: (particle, energy, torodial stress, parallel stress, exchange)

description:
    calculate the QL weights using the width and eigenvalues from the first pass as reference
"""
function secondPass!(inputs::InputTJLF{T}, satParams::SaturationParameters{T},outputHermite::OutputHermite{T},
    kx0_e::T,
    firstPass_eigenvalue::Array{T,3}, secondPass_eigenvalue::Array{T,3}, QL_weights::Array{T,5}, ky_index::Int, field_weight_out::Array{Complex{T},4};
    phi_bar_matrix::Matrix{T} = Matrix{T}(undef, 0, 0), use_gpu::Bool=false) where T<:Real

    # input values
    ns = inputs.NS
    ns0 = ifelse(inputs.ADIABATIC_ELEC, 2, 1)
    nbasis_max_in = inputs.NBASIS_MAX
    nbasis_min_in = inputs.NBASIS_MIN
    vexb_shear_s = inputs.VEXB_SHEAR*inputs.SIGN_IT

    # saturation values
    R_unit = satParams.R_unit

    # initialize reference eigenvalue arrays
    gamma_reference_kx0 = similar(firstPass_eigenvalue[:,1,1])
    freq_reference_kx0 = similar(firstPass_eigenvalue[:,1,2])

    ky = inputs.KY_SPECTRUM[ky_index]

    if(inputs.NEW_EIKONAL)
        gamma_reference_kx0 .= firstPass_eigenvalue[:,ky_index,1]
        freq_reference_kx0 .= firstPass_eigenvalue[:,ky_index,2]
        nbasis = nbasis_max_in

        nmodes_out, gamma_out, freq_out,
        particle_QL_out,energy_QL_out,stress_tor_QL_out,stress_par_QL_out,exchange_QL_out,
        _, local_fwo, phi_bar_out = tjlf_LS(inputs, satParams, outputHermite, ky, nbasis, vexb_shear_s, ky_index;
                    kx0_e, gamma_reference_kx0, freq_reference_kx0, use_gpu=use_gpu)
        field_weight_out[:,:,1:nmodes_out,ky_index] .= local_fwo

        gamma_nb_min_out = gamma_out[1]
    else
        error("NOT IMPLEMENTED YET -DSUN")
    end

    unstable = true
    if inputs.IBRANCH==0
        gamma_max = max(gamma_out[1],gamma_out[2])
    else
        gamma_max = max(gamma_out[1],0.0)
    end
    if(gamma_max == 0.0 || gamma_nb_min_out == 0.0) unstable = false end

    # CRITICAL FIX: Store eigenvalues returned by tjlf_LS (which are first pass eigenvalues in spectral shift mode)
    # This matches TGLF behavior where second pass returns first pass eigenvalues for spectral shift
    if nmodes_out > 0
        secondPass_eigenvalue[1:nmodes_out,ky_index,1] .= gamma_out[1:nmodes_out]
        secondPass_eigenvalue[1:nmodes_out,ky_index,2] .= freq_out[1:nmodes_out]
    else
        # When eigensolver completely fails (nmodes_out = 0), store zeros in first mode
        secondPass_eigenvalue[1,ky_index,1] = 0.0
        secondPass_eigenvalue[1,ky_index,2] = 0.0
    end

    if(unstable)
        # println("DSUN")
        gamma_cutoff = 0.1*ky/R_unit
        rexp = 1.0
        reduce = 1.0
        if(nbasis_max_in != nbasis_min_in)
            if(gamma_nb_min_out < gamma_out[1] && gamma_nb_min_out < gamma_cutoff)
                reduce = (gamma_nb_min_out/gamma_cutoff)^rexp
            end
        end

        @views QL_weights[:,ns0:ns,1:nmodes_out,ky_index,1] .= particle_QL_out[:,ns0:ns,1:nmodes_out]
        @views QL_weights[:,ns0:ns,1:nmodes_out,ky_index,2] .= energy_QL_out[:,ns0:ns,1:nmodes_out]
        @views QL_weights[:,ns0:ns,1:nmodes_out,ky_index,3] .= stress_tor_QL_out[:,ns0:ns,1:nmodes_out]
        @views QL_weights[:,ns0:ns,1:nmodes_out,ky_index,4] .= stress_par_QL_out[:,ns0:ns,1:nmodes_out]
        @views QL_weights[:,ns0:ns,1:nmodes_out,ky_index,5] .= exchange_QL_out[:,ns0:ns,1:nmodes_out]
        if !isempty(phi_bar_matrix)
            phi_bar_matrix[1:nmodes_out,ky_index] .= vec(phi_bar_out)
        end

    end

    # recompute spectrum using non-local in ky multiscale model
    # if(sat_rule_in >= 1) get_multiscale_spectrum(inputs) end
    # if(new_eikonal_in) eikonal_unsaved = false end
    # gamma_out[1] = gmax
    # freq_out[1] = fmax
    # inputs.NEW_EIKONAL = true  # reset default for next call to tjlf_TM
end